// Pump.fun Bot Sprint: Make Bot And Win — momentum bot (Net PnL).
//
// Strategy, written from scratch for the agent-fun/replay/v2 protocol:
//  - Track each mint's recent trades (ring buffer, <=80) with post-trade price.
//  - Enter on accelerating buy inflow: recent-half buy volume >= 1.5x the older
//    half AND >= 2x recent sell volume, >= 4 distinct buyers, price >= 92% of
//    the window high, real SOL reserve >= 2 SOL (so the 1% size cap still
//    allows a >= 0.02 SOL buy), and room under the 5-open-position cap.
//  - Size: min(1% of real SOL reserve, 0.05 SOL) per reply; pyramid at most
//    3 buys per mint, only while the signal holds and price is above the
//    average entry cost.
//  - Exit the whole position: take-profit +25%, stop-loss -15%, trailing stop
//    12% below the peak once the peak is >= +10%, or stale after ~2000 slots.
//  - Deterministic: a pure function of the batches (no clock, no randomness,
//    Map insertion order only). The harness executes the bot twice and the two
//    action logs must match byte for byte.

import {
  runBot,
  LAMPORTS_PER_SOL,
  type Batch,
  type BotState,
  type OrderInput,
} from './vendor/makefun-bot.ts';

const SOL = 1_000_000_000n;
const BUY_SIZE = 50_000_000n; // 0.05 SOL per buy
const MIN_BUY = 20_000_000n; // 0.02 SOL; below this the 105k-lamport tx fee eats too much
const MIN_REAL_RESERVE = 2n * SOL; // 2 SOL real reserve before a mint is tradable
const MAX_TRADES = 80;
const MIN_TRADES = 15;
const MIN_BUYERS = 4;
const MAX_BUYS_PER_MINT = 3;
const TP_RET = 1.25;
const SL_RET = 0.85;
const TRAIL_ARM_RET = 1.1;
const TRAIL_DROP = 0.88;
const STALE_SLOTS = 2000;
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
  const half = Math.ceil(trades.length / 2);
  const recent = trades.slice(-half);
  const older = trades.slice(0, trades.length - half);
  let buyRecent = 0;
  let sellRecent = 0;
  let buyOlder = 0;
  const buyers = new Set<string>();
  for (const r of recent) {
    if (r.isBuy) {
      buyRecent += r.sol;
      buyers.add(r.user);
    } else {
      sellRecent += r.sol;
    }
  }
  for (const r of older) if (r.isBuy) buyOlder += r.sol;
  if (buyRecent < 1.5 * buyOlder) return false;
  if (buyRecent < 2 * sellRecent) return false;
  if (buyers.size < MIN_BUYERS) return false;
  let high = 0;
  for (const r of trades) if (r.price > high) high = r.price;
  if (high <= 0 || price < 0.92 * high) return false;
  const curve = state.curves.get(mint);
  if (curve === undefined || curve.complete) return false;
  if (curve.real_quote_reserves < MIN_REAL_RESERVE) return false;
  // Count buys still in flight toward the pyramid cap: fills land 2 slots
  // after the decision, so without this the bot would over-pyramid while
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
        // Pyramid: a second/third buy only above the average entry cost.
        const t = tracks.get(mint);
        if (t !== undefined && t.buys > 0) {
          const avg = avgCostOf(state, mint);
          if (avg === null || price <= avg * 1.02) continue;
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
