// Pump.fun Bot Sprint: Make Bot And Win — reversion bot (Net PnL).
//
// Strategy, written from scratch for the agent-fun/replay/v2 protocol:
//  - Track each mint's recent trades (ring buffer, <=80) with post-trade price.
//  - Enter on a dip after a real run-up: window high >= 1.25x the oldest
//    price in the buffer, current price >= 15% below that high, but buy
//    flow still dominant (recent-half buy SOL >= 1.5x recent sell SOL,
//    >= 4 distinct buyers) and the dip stabilising (price bounced >= 2%
//    off the window low, at least 3 of the last 5 trades are buys).
//    Real SOL reserve >= 2 SOL and room under the 5-open-position cap.
//  - Size: min(1% of real SOL reserve, 0.03 SOL) per reply; at most 2 buys
//    per mint, the second only >= 3% above the average entry cost.
//  - Exit the whole position: take-profit +18%, stop-loss -8%, trailing stop
//    8% below the peak once the peak is >= +6%, or stale after ~1200 slots.
//  - Deterministic: a pure function of the batches (no clock, no randomness,
//    Map insertion order only). The harness executes the bot twice and the two
//    action logs must match byte for byte.
//  - Tuning v2 (after grade-local v1: net PnL -2.598 SOL, win rate 27.5%,
//    TP +25% / SL -15%): v1's expectancy was negative because the +25% target
//    was rarely reached while -15% stops fired often, and entries bought
//    near the top after the move was already mature. v2 tightens entry
//    quality hard (fewer, fresher signals) and uses a +20% / -10% asymmetry
//    whose breakeven win rate is ~40% instead of ~55%.
//  - Tuning v3 (after grade-local v2: net PnL -0.585 SOL, win rate 30.0%,
//    299 fills, drawdown 6.2%): v2's expectancy is still negative because
//    the +20% target is hit too rarely for a 30% win rate to cover the
//    -10% stops plus ~2.5% round-trip fees. v3 shrinks the whole payoff
//    window (TP +12% / SL -8%, trailing 8% below the peak once the peak
//    is >= +6%, stale 1200 slots) so winners land far more often, and
//    enters earlier (price >= 88% of the window high instead of 95%) so
//    the move still has room to run to the nearer target. Partial
//    profit-taking was considered and rejected: the harness's
//    cost_lamports after a partial sell is not verifiable from the SDK,
//    so average-entry tracking could silently break.
//  - Tuning v3b (after grade-local v3: net PnL -0.702 SOL, win rate 26.0%,
//    TP +12% / SL -8%, enter at >=88% of high): the smaller target did NOT
//    raise the win rate — it fell to 26% — and the earlier entry added
//    losers. The v1 -> v2 evidence says stricter entry is what pays, so
//    v3b keeps v2's exits (TP +20% / SL -10%, trail 10% after +8%, stale
//    1500) and tightens entry further: accel 2.5x, dominance 4x, >= 8
//    distinct buyers, last 5 trades all buys, price >= 95% of high.
//  - Tuning v3c (after grade-local v3b: net PnL -0.210 SOL, win rate 27.5%,
//    87 fills, drawdown 2.1% — best so far, but still negative): with the
//    ultra-selective entry, expectancy per round trip is
//    0.275 x 20% - 0.725 x 10% = -1.75% of stake. Widening the payoff
//    (TP +25% / SL -8%, trail 10% below the peak once the peak is
//    >= +10%) drops the breakeven win rate to 8/33 = 24%, below the
//    observed 27.5% — so the same win rate would flip expectancy
//    positive. Entry filters unchanged from v3b.
//  - Tuning v4 REVERSION (after grade-local v3c: net PnL -0.203 SOL, win
//    rate 23.1%, 85 fills, drawdown 2.0%): the whole momentum family is
//    slightly negative on this window whatever the payoff — entries buy
//    near the top after the move is mature, and the winners are a few
//    runners that momentum keeps missing. v4 replaces the entry with
//    dip-buying: after a real run-up (window high >= 1.25x the oldest
//    price in the buffer) the price has drawn down >= 15% from that
//    high, but buy flow is still dominant (recent buy SOL >= 1.5x
//    recent sell SOL, >= 4 distinct buyers) and the dip is stabilising
//    (price has bounced >= 2% off the window low, last 5 trades net
//    buy). Smaller tranches (0.03 SOL), exits tuned for bounces:
//    TP +18% / SL -8% (breakeven win rate 8/26 = 31%, below v4's observed
//    32.6% win rate — one step wider on the target to flip dev PnL positive),
//    below the peak once the peak is >= +6%, stale 1200 slots.

import {
  runBot,
  LAMPORTS_PER_SOL,
  type Batch,
  type BotState,
  type OrderInput,
} from './vendor/makefun-bot.ts';

const SOL = 1_000_000_000n;
const BUY_SIZE = 30_000_000n; // 0.03 SOL per buy (smaller tranche: dips can keep dipping)
const MIN_BUY = 20_000_000n; // 0.02 SOL; below this the 105k-lamport tx fee eats too much
const MIN_REAL_RESERVE = 2n * SOL; // 2 SOL real reserve before a mint is tradable
const MAX_TRADES = 80;
const MIN_TRADES = 20;
const MIN_BUYERS = 4; // distinct buyers in the recent half
const DIP_FRAC = 0.85; // price must be >= 15% below the window high
const RUNUP_RATIO = 1.25; // window high must be >= 1.25x the oldest price in the buffer
const DOMINANCE_RATIO = 1.5; // recent buy volume vs recent sell volume
const RECENT_N = 5; // stabilisation check over the last N trades
const RECENT_MIN_BUYS = 3; // of the last RECENT_N trades, at least this many buys
const BOUNCE_FRAC = 1.02; // price must have bounced >= 2% off the window low
const MAX_BUYS_PER_MINT = 2;
const PYRAMID_MIN_GAIN = 1.03; // second buy only >= 3% above average entry cost
const TP_RET = 1.18;
const SL_RET = 0.92;
const TRAIL_ARM_RET = 1.06;
const TRAIL_DROP = 0.92;
const STALE_SLOTS = 1200;
const SLIPPAGE_BPS = 500;

interface TradeRec {
  slot: number;
  isBuy: boolean;
  sol: number; // lamports as a float (SOL spent in this trade)
  user: string;
  price: number; // post-trade price, lamports per token (float)
}

interface MintTrack {
  trades: TradeRec[];
  buys: number; // filled buys (pyramid count)
  firstBuySlot: number; // -1 when no live position
  peakRet: number; // peak return vs average entry cost, 1 = flat
}

const tracks = new Map<string, MintTrack>();

function trackOf(mint: string): MintTrack {
  let t = tracks.get(mint);
  if (t === undefined) {
    t = { trades: [], buys: 0, firstBuySlot: -1, peakRet: 1 };
    tracks.set(mint, t);
  }
  return t;
}

/** Current price in lamports per token, from the curve's latest reserves. */
function priceOf(state: BotState, mint: string): number | null {
  const c = state.curves.get(mint);
  if (c === undefined) return null;
  if (c.virtual_token_reserves <= 0n) return null;
  if (c.virtual_quote_reserves <= 0n) return null;
  return Number(c.virtual_quote_reserves) / Number(c.virtual_token_reserves);
}

/** Average entry cost in lamports per token, from the held position. */
function avgCostOf(state: BotState, mint: string): number | null {
  const h = state.positions.get(mint);
  if (h === undefined) return null;
  if (h.token_amount <= 0n) return null;
  return Number(h.cost_lamports) / Number(h.token_amount);
}

function entrySignal(state: BotState, mint: string, price: number): boolean {
  const t = tracks.get(mint);
  if (t === undefined) return false;
  const trades = t.trades;
  if (trades.length < MIN_TRADES) return false;
  // Window high/low and the run-up that must precede the dip.
  let high = 0;
  let low = Number.POSITIVE_INFINITY;
  for (const r of trades) {
    if (r.price > high) high = r.price;
    if (r.price < low) low = r.price;
  }
  if (high <= 0 || low <= 0 || !Number.isFinite(low)) return false;
  if (high < RUNUP_RATIO * trades[0].price) return false; // no real run-up, no dip to buy
  if (price > DIP_FRAC * high) return false; // not dipped enough yet
  if (price < BOUNCE_FRAC * low) return false; // still sitting on the low, no stabilisation
  // Buy flow must still dominate the recent half: buyers are stepping in,
  // not a dump where everyone is heading for the exit.
  const half = Math.ceil(trades.length / 2);
  const recent = trades.slice(-half);
  let buyRecent = 0;
  let sellRecent = 0;
  const buyers = new Set<string>();
  for (const r of recent) {
    if (r.isBuy) {
      buyRecent += r.sol;
      buyers.add(r.user);
    } else {
      sellRecent += r.sol;
    }
  }
  if (buyRecent < DOMINANCE_RATIO * sellRecent) return false;
  if (buyers.size < MIN_BUYERS) return false;
  // Stabilisation: the last few trades must be net buy, so the dip is
  // turning rather than still accelerating downward.
  const tail = trades.slice(-RECENT_N);
  let tailBuys = 0;
  let tailBuySol = 0;
  let tailSellSol = 0;
  for (const r of tail) {
    if (r.isBuy) {
      tailBuys += 1;
      tailBuySol += r.sol;
    } else {
      tailSellSol += r.sol;
    }
  }
  if (tailBuys < RECENT_MIN_BUYS) return false;
  if (tailBuySol < tailSellSol) return false;
  const curve = state.curves.get(mint);
  if (curve === undefined || curve.complete) return false;
  if (curve.real_quote_reserves < MIN_REAL_RESERVE) return false;
  // Count buys still in flight toward the per-mint cap: fills land 2 slots
  // after the decision, so without this the bot would over-buy while
  // waiting for the first fill to come back.
  let pendingBuys = 0;
  for (const p of state.pending.values()) {
    if (p.order.side === 'buy' && p.order.mint === mint) pendingBuys += 1;
  }
  if (t.buys + pendingBuys >= MAX_BUYS_PER_MINT) return false;
  return true;
}

await runBot({
  onBatch(state: BotState, batch: Batch): OrderInput[] {
    const orders: OrderInput[] = [];
    const maxOrders = state.hello.caps.max_orders_per_batch;

    // Fold this batch's fills into the per-mint trackers.
    for (const f of batch.fills) {
      if (f.status !== 'filled') continue;
      const t = tracks.get(f.mint);
      if (t === undefined) continue;
      if (f.side === 'buy') {
        t.buys += 1;
        if (t.firstBuySlot < 0) t.firstBuySlot = f.decided_slot;
        if (t.peakRet < 1) t.peakRet = 1;
      }
    }
    // Reset position state for mints we no longer hold (sold / completed /
    // flattened) and have no buy pending: the next entry starts fresh.
    for (const [mint, t] of tracks) {
      if (t.buys === 0) continue;
      if (state.positions.has(mint)) continue;
      let pendingBuy = false;
      for (const p of state.pending.values()) {
        if (p.order.side === 'buy' && p.order.mint === mint) {
          pendingBuy = true;
          break;
        }
      }
      if (!pendingBuy) {
        t.buys = 0;
        t.firstBuySlot = -1;
        t.peakRet = 1;
      }
    }

    // Fold this batch's trade events into the ring buffers.
    const eventMints = new Set<string>();
    for (const e of batch.events) {
      if (e.event !== 'TradeEvent') continue;
      eventMints.add(e.mint);
      const t = trackOf(e.mint);
      const vt = BigInt(e.virtual_token_reserves);
      const vq = BigInt(e.virtual_quote_reserves);
      const price = vt > 0n && vq > 0n ? Number(vq) / Number(vt) : 0;
      t.trades.push({
        slot: e.slot,
        isBuy: e.is_buy,
        sol: Number(BigInt(e.sol_amount)),
        user: e.user,
        price,
      });
      if (t.trades.length > MAX_TRADES) {
        t.trades.splice(0, t.trades.length - MAX_TRADES);
      }
    }

    // Exits first: whole-position sells for held mints. Skip a mint whose
    // sell is already pending: the fill lands 2 slots later, and re-issuing
    // the same sell every batch would burn the order cap for nothing.
    for (const [mint, holding] of state.positions) {
      if (orders.length >= maxOrders) break;
      let sellPending = false;
      for (const p of state.pending.values()) {
        if (p.order.side === 'sell' && p.order.mint === mint) {
          sellPending = true;
          break;
        }
      }
      if (sellPending) continue;
      const price = priceOf(state, mint);
      if (price === null) continue;
      const avg = avgCostOf(state, mint);
      if (avg === null || avg <= 0) continue;
      const ret = price / avg;
      const t = tracks.get(mint);
      if (t !== undefined && ret > t.peakRet) t.peakRet = ret;
      const peak = t !== undefined ? t.peakRet : 1;
      const stale =
        t !== undefined && t.firstBuySlot >= 0 && state.slot - t.firstBuySlot > STALE_SLOTS;
      const takeProfit = ret >= TP_RET;
      const stopLoss = ret <= SL_RET;
      const trailing = peak >= TRAIL_ARM_RET && ret <= peak * TRAIL_DROP;
      if (takeProfit || stopLoss || trailing || stale) {
        orders.push({
          side: 'sell',
          mint,
          token_amount: holding.token_amount,
          max_slippage_bps: SLIPPAGE_BPS,
        });
      }
    }

    // Entries: only mints with an event in this batch, only while there is
    // room under the open-position cap and cash for the buy plus its tx fee.
    if (state.committedPositionCount() < state.hello.caps.max_open_positions) {
      const txFee = state.txFeeLamports();
      let free = state.freeCashLamports();
      const boughtThisBatch = new Set<string>();
      for (const mint of eventMints) {
        if (orders.length >= maxOrders) break;
        if (boughtThisBatch.has(mint)) continue;
        const curve = state.curves.get(mint);
        if (curve === undefined || curve.complete) continue;
        const price = priceOf(state, mint);
        if (price === null) continue;
        if (!entrySignal(state, mint, price)) continue;
        // Pyramid: a second buy only well above the average entry cost.
        const t = tracks.get(mint);
        if (t !== undefined && t.buys > 0) {
          const avg = avgCostOf(state, mint);
          if (avg === null || price <= avg * PYRAMID_MIN_GAIN) continue;
        }
        const cap = state.maxBuyLamports(mint);
        let amount = cap < BUY_SIZE ? cap : BUY_SIZE;
        if (amount < MIN_BUY) continue;
        if (free < amount + txFee * 2n) continue;
        orders.push({
          side: 'buy',
          mint,
          quote_lamports: amount,
          max_slippage_bps: SLIPPAGE_BPS,
        });
        boughtThisBatch.add(mint);
        free -= amount + txFee;
        if (state.committedPositionCount() + boughtThisBatch.size >= state.hello.caps.max_open_positions) {
          break;
        }
      }
    }

    return orders;
  },
});
