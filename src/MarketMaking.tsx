import { useEffect, useRef, useState } from "react";
import type { FormEvent } from "react";
import {
    Area, AreaChart, CartesianGrid, Line, LineChart, ReferenceLine,
    ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import OrderBookHeatmap from "./OrderBookHeatmap";
import type { HeatmapColumn } from "./OrderBookHeatmap";
import "./marketMaking.css";

interface LiveBook {
    venue: string;
    pair: string;
    binSize: number;
    bids: [number, number][];
    asks: [number, number][];
    trades: [number, number, number, number][];
    orders: number;
    eventsPerSecond: number;
    ageSeconds: number;
    archive: {
        bytes: number;
        hours: number;
        since: number | null;
        paused: boolean;
        integrity: number | null;
    };
    columns: HeatmapColumn[];
}

interface StrategyResult {
    name: string;
    grossPnl: number;
    fees: number;
    netPnl: number;
    spreadPnl: number;
    inventoryPnl: number;
    volume: number;
    fills: number;
    breakEvenFeeBps: number | null;
    spreadBps: number | null;
    markouts: { seconds: number; bps: number | null; fills: number }[];
    maxInventory: number;
    finalInventory: number;
    maxDrawdown: number;
    twoSidedPercent: number;
    netPerHour: number | null;
    netPerHourInterval: [number, number] | null;
    curve: { t: number; net: number; inventory: number }[];
}

interface BacktestResult {
    generated: number;
    parameters: {
        hours: number; size: number; maxInventory: number; halfSpreadBps: number;
        risk: number; horizon: number; latencyMs: number; feeBps: number; warmupSeconds: number;
    };
    data: {
        from: number; to: number; hours: number; events: number; trades: number; gaps: number;
        marketVolume: number; medianSpreadBps: number; volatilityBpsPerMinute: number; fillDecayBps: number;
    };
    signal: { horizonSeconds: number; correlation: number; standardError: number; samples: number } | null;
    strategies: StrategyResult[];
}

interface Props {
    apiBaseUrl: string;
    backendReady: boolean;
}

const COLORS = ["var(--s1)", "var(--s2)", "var(--s3)", "var(--s4)"];
const BOOK_WINDOW_BPS = 12;
const HISTORY_MS = 15 * 60 * 1000;

const number = (value: number, digits = 2) =>
    value.toLocaleString("en-GB", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const signed = (value: number, digits = 2) => {
    const text = number(Math.abs(value), digits);
    if (!/[1-9]/.test(text)) return text;
    return `${value > 0 ? "+" : "−"}${text}`;
};
const compact = (value: number) =>
    value.toLocaleString("en-GB", { notation: "compact", maximumFractionDigits: 1 });
const clock = (t: number) =>
    new Date(t).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
const moment = (t: number) =>
    new Date(t).toLocaleString("en-GB", {
        day: "numeric", month: "short", year: "numeric", hour: "2-digit", minute: "2-digit",
    });

function cumulativeDepth(book: LiveBook, mid: number) {
    const low = mid * (1 - BOOK_WINDOW_BPS / 1e4);
    const high = mid * (1 + BOOK_WINDOW_BPS / 1e4);
    const side = (levels: [number, number][], key: "bid" | "ask") => {
        let total = 0;
        return levels
            .filter(([price]) => price >= low && price <= high)
            .map(([price, amount]) => {
                total += amount;
                return { price, [key]: total } as { price: number; bid?: number; ask?: number };
            });
    };
    return [...side(book.bids, "bid").reverse(), ...side(book.asks, "ask")];
}

function LiveSection({ apiBaseUrl, backendReady }: Props) {
    const [book, setBook] = useState<LiveBook | null>(null);
    const [columns, setColumns] = useState<HeatmapColumn[]>([]);
    const [failed, setFailed] = useState(false);
    const since = useRef(0);

    useEffect(() => {
        if (!backendReady) return;
        let stopped = false;
        let timer = 0;
        async function poll() {
            let wait = 1000;
            if (!document.hidden) {
                try {
                    const response = await fetch(
                        `${apiBaseUrl}/api/market-making/live?since=${since.current}`,
                        { signal: AbortSignal.timeout(10000) },
                    );
                    if (!response.ok) throw new Error(String(response.status));
                    const data: LiveBook = await response.json();
                    if (stopped) return;
                    const fresh = data.columns.filter((column) => column.t > since.current);
                    if (fresh.length) {
                        const newest = fresh[fresh.length - 1].t;
                        since.current = newest;
                        setColumns((old) =>
                            [...old, ...fresh].filter((column) => column.t > newest - HISTORY_MS));
                    }
                    setBook(data);
                    setFailed(false);
                } catch {
                    if (stopped) return;
                    setFailed(true);
                    wait = 5000;
                }
            }
            if (!stopped) timer = window.setTimeout(poll, wait);
        }
        poll();
        return () => {
            stopped = true;
            window.clearTimeout(timer);
        };
    }, [apiBaseUrl, backendReady]);

    const bid = book?.bids[0]?.[0];
    const ask = book?.asks[0]?.[0];
    const mid = bid !== undefined && ask !== undefined ? (bid + ask) / 2 : null;
    const size = (levels: [number, number][]) => levels.slice(0, 5).reduce((sum, level) => sum + level[1], 0);
    const imbalance = book ? (size(book.bids) - size(book.asks)) / (size(book.bids) + size(book.asks)) : 0;
    const stale = failed || (book !== null && book.ageSeconds > 15);

    return (
        <section className="mm-section" aria-labelledby="mm-live">
            <div className="mm-heading">
                <h2 id="mm-live">Live order book</h2>
                <span className={`mm-status ${stale || !book ? "off" : "on"}`}>
                    {stale ? "Feed interrupted" : book ? "Live" : "Connecting"}
                </span>
            </div>

            {!book || mid === null || bid === undefined || ask === undefined ? (
                <p className="mm-empty">
                    {failed
                        ? "The recording computer is offline at the moment. The backtest below is stored with this page and still works."
                        : "Connecting to the recorder."}
                </p>
            ) : (
                <>
                    <dl className="mm-stats">
                        <div><dt>{book.venue} {book.pair} mid</dt><dd>€{number(mid)}</dd></div>
                        <div><dt>Spread</dt><dd>{number((ask - bid) / mid * 1e4)} bps</dd></div>
                        <div><dt>Imbalance, top 5 levels</dt><dd>{signed(imbalance)}</dd></div>
                        <div><dt>Resting orders</dt><dd>{number(book.orders, 0)}</dd></div>
                        <div><dt>Order events</dt><dd>{number(book.eventsPerSecond, 0)} per second</dd></div>
                    </dl>

                    <h3>Resting volume by price, last 15 minutes</h3>
                    <OrderBookHeatmap columns={columns} binSize={book.binSize} />

                    <div className="mm-columns">
                        <div>
                            <h3>Cumulative depth within {BOOK_WINDOW_BPS} bps of mid</h3>
                            <div className="mm-chart">
                                <ResponsiveContainer width="100%" height="100%">
                                    <AreaChart data={cumulativeDepth(book, mid)} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
                                        <CartesianGrid vertical={false} stroke="var(--grid)" />
                                        <XAxis dataKey="price" type="number" domain={["dataMin", "dataMax"]}
                                            tickFormatter={(value) => number(value, 0)} tickCount={5} minTickGap={30} stroke="var(--axis)" />
                                        <YAxis width={46} unit=" ₿" stroke="var(--axis)" />
                                        <Tooltip labelFormatter={(value) => `€${number(Number(value))}`}
                                            formatter={(value) => `${number(Number(value), 3)} BTC`} />
                                        <Area type="stepBefore" dataKey="bid" name="Bids" stroke="var(--s1)" fill="var(--s1)"
                                            fillOpacity={0.18} strokeWidth={2} isAnimationActive={false} />
                                        <Area type="stepAfter" dataKey="ask" name="Asks" stroke="var(--s2)" fill="var(--s2)"
                                            fillOpacity={0.18} strokeWidth={2} isAnimationActive={false} />
                                    </AreaChart>
                                </ResponsiveContainer>
                            </div>
                            <Legend items={[["Bids", "var(--s1)"], ["Asks", "var(--s2)"]]} />
                        </div>
                        <div>
                            <h3>Latest trades</h3>
                            <table className="mm-table mm-tape">
                                <thead><tr><th>Time</th><th>Taker</th><th>Price</th><th>BTC</th></tr></thead>
                                <tbody>
                                    {book.trades.slice(0, 9).map(([t, price, amount, taker], index) => (
                                        <tr key={`${t}-${index}`}>
                                            <td>{new Date(t).toLocaleTimeString("en-GB")}</td>
                                            <td>{taker === 0 ? "Buy" : "Sell"}</td>
                                            <td>{number(price)}</td>
                                            <td>{number(amount, 5)}</td>
                                        </tr>
                                    ))}
                                </tbody>
                            </table>
                        </div>
                    </div>

                    <p className="mm-note">
                        Archive so far: {number(book.archive.hours, 1)} hours, {number(book.archive.bytes / 1e6, 0)} MB compressed
                        {book.archive.since ? `, since ${moment(book.archive.since * 1000)}` : ""}.
                        {book.archive.integrity !== null &&
                            ` At the last check against the exchange's own snapshot, ${number(book.archive.integrity * 100, 1)}% of the 300 orders nearest the mid matched.`}
                        {book.archive.paused && " Recording is paused because the disk is nearly full."}
                    </p>
                </>
            )}
        </section>
    );
}

function Legend({ items }: { items: [string, string][] }) {
    return (
        <ul className="mm-legend">
            {items.map(([label, color]) => (
                <li key={label}><i style={{ background: color }} />{label}</li>
            ))}
        </ul>
    );
}

const FIELDS = [
    { key: "hours", label: "Hours of data", min: 0.5, max: 12, step: 0.5 },
    { key: "size", label: "Order size (BTC)", min: 0.001, max: 1, step: 0.001 },
    { key: "max_inventory", label: "Inventory limit (BTC)", min: 0.001, max: 10, step: 0.001 },
    { key: "latency_ms", label: "Latency (ms)", min: 0, max: 5000, step: 1 },
    { key: "half_spread_bps", label: "Fixed half-spread (bps)", min: 0.05, max: 50, step: 0.05 },
    { key: "risk", label: "Risk aversion", min: 0.001, max: 2, step: 0.001 },
    { key: "horizon", label: "Risk horizon (s)", min: 1, max: 3600, step: 1 },
    { key: "fee_bps", label: "Maker fee (bps)", min: -5, max: 50, step: 0.1 },
] as const;

type Parameters = Record<(typeof FIELDS)[number]["key"], string>;

const DEFAULTS: Parameters = {
    hours: "6", size: "0.01", max_inventory: "0.05", latency_ms: "100",
    half_spread_bps: "2", risk: "0.05", horizon: "60", fee_bps: "0",
};

function merged(result: BacktestResult, field: "net" | "inventory") {
    return result.strategies[0].curve.map((point, index) => ({
        t: point.t,
        ...Object.fromEntries(result.strategies.map((s, i) => [`v${i}`, s.curve[index]?.[field]])),
    }));
}

function Findings({ result }: { result: BacktestResult }) {
    const best = [...result.strategies].sort((a, b) => b.netPnl - a.netPnl)[0];
    const interval = best.netPerHourInterval;
    const { signal } = result;
    const fee = result.parameters.feeBps;
    const limited = result.strategies.every((s) => s.fills < 30);
    return (
        <ul className="mm-findings">
            <li>
                {limited
                    ? "Too few fills so far to rank the strategies."
                    : best.netPnl > 0
                        ? `${best.name} has the highest result: ${signed(best.netPnl)} € from ${best.fills} fills${fee ? ` after a ${fee} bps maker fee` : " before fees"}.`
                        : `No strategy made money${fee ? ` after a ${fee} bps maker fee` : ", even before fees"}. The smallest loss is ${signed(best.netPnl)} € (${best.name}).`}
                {interval && !limited
                    ? ` Per hour that is ${signed(best.netPerHour ?? 0)} €, with a 95% interval of ${signed(interval[0])} to ${signed(interval[1])} €${interval[0] <= 0 && interval[1] >= 0 ? ", so it cannot be told apart from zero." : "."}`
                    : ""}
                {interval && !limited && interval[0] > 0 && " Picking the best of four makes this interval optimistic."}
            </li>
            {!limited && best.breakEvenFeeBps !== null && (
                <li>
                    {best.breakEvenFeeBps > 0
                        ? `Its gross edge is ${number(best.breakEvenFeeBps)} bps of traded volume. Any maker fee above that turns it into a loss; retail maker fees are typically tens of basis points.`
                        : `Its gross edge is ${signed(best.breakEvenFeeBps)} bps of traded volume, so it would need a maker rebate to break even.`}
                </li>
            )}
            {signal && (
                <li>
                    The flow signal's forecast of the next {signal.horizonSeconds} seconds correlates {signed(signal.correlation)} with
                    the actual move ({signal.samples} non-overlapping samples, standard error {number(signal.standardError)}).
                </li>
            )}
        </ul>
    );
}

function Backtest({ apiBaseUrl, backendReady }: Props) {
    const [parameters, setParameters] = useState<Parameters>(DEFAULTS);
    const [result, setResult] = useState<BacktestResult | null>(null);
    const [stored, setStored] = useState(true);
    const [running, setRunning] = useState("");
    const [error, setError] = useState("");
    const active = useRef(true);

    useEffect(() => {
        active.current = true;
        fetch("/market-making-report.json", { cache: "no-cache" })
            .then((response) => (response.ok ? response.json() : Promise.reject()))
            .then((data: BacktestResult) => setResult((current) => current ?? data))
            .catch(() => undefined);
        return () => { active.current = false; };
    }, []);

    async function run(event: FormEvent) {
        event.preventDefault();
        setError("");
        setRunning("Replaying the order book");
        try {
            const query = new URLSearchParams(parameters);
            const deadline = Date.now() + 6 * 60 * 1000;
            while (active.current) {
                const response = await fetch(`${apiBaseUrl}/api/market-making/backtest?${query}`);
                const body = await response.json();
                if (!response.ok) {
                    throw new Error(typeof body.detail === "string" ? body.detail : "One of the values is out of range.");
                }
                if (body.status === "complete") {
                    setResult(body.data);
                    setStored(false);
                    break;
                }
                if (Date.now() > deadline) throw new Error("The backtest took too long. Choose fewer hours.");
                setRunning(body.status === "waiting" ? "Waiting for another backtest to finish" : "Replaying the order book");
                await new Promise((resolve) => setTimeout(resolve, 1500));
            }
        } catch (failure) {
            setError(failure instanceof TypeError ? "The recording computer could not be reached." : String((failure as Error).message));
        } finally {
            setRunning("");
        }
    }

    const names: [string, string][] = result?.strategies.map((s, i) => [s.name, COLORS[i]]) ?? [];
    const label = (key: unknown) => names[Number(String(key).slice(1))]?.[0] ?? "";

    return (
        <section className="mm-section" aria-labelledby="mm-backtest">
            <h2 id="mm-backtest">Backtest</h2>
            <p className="mm-lead">
                Four strategies quote both sides of the same recorded book. Simulation only; no orders are sent.
            </p>

            {result && (
                <>
                    <p className="mm-note">
                        {stored ? "Stored run" : "New run"}: {moment(result.data.from)} to {moment(result.data.to)},
                        {" "}{compact(result.data.events)} order events, {number(result.data.trades, 0)} trades,
                        {" "}median spread {number(result.data.medianSpreadBps)} bps.
                        {result.data.gaps > 0 && ` ${result.data.gaps} feed interruption${result.data.gaps > 1 ? "s" : ""}; quotes are pulled during these.`}
                    </p>
                    {result.data.hours < 24 && (
                        <p className="mm-warning">
                            <strong>Preliminary.</strong> This run covers {number(result.data.hours, 1)} hours of one market,
                            far too little to judge whether a strategy is profitable.
                        </p>
                    )}
                    <Findings result={result} />

                    <div className="mm-scroll">
                        <table className="mm-table">
                            <thead>
                                <tr>
                                    <th>Strategy</th>
                                    <th>Net P&L</th>
                                    <th>From spread</th>
                                    <th>From inventory</th>
                                    <th>Fees</th>
                                    <th>Break-even fee</th>
                                    <th>Fills</th>
                                    <th>Volume</th>
                                    <th>Max inventory</th>
                                    <th>Max drawdown</th>
                                </tr>
                            </thead>
                            <tbody>
                                {result.strategies.map((s, index) => (
                                    <tr key={s.name}>
                                        <td><i className="mm-swatch" style={{ background: COLORS[index] }} />{s.name}</td>
                                        <td><strong>{signed(s.netPnl)} €</strong></td>
                                        <td>{signed(s.spreadPnl)} €</td>
                                        <td>{signed(s.inventoryPnl)} €</td>
                                        <td>{number(s.fees)} €</td>
                                        <td>{s.breakEvenFeeBps === null ? "–" : `${signed(s.breakEvenFeeBps)} bps`}</td>
                                        <td>{s.fills}</td>
                                        <td>€{compact(s.volume)}</td>
                                        <td>{number(s.maxInventory, 3)} BTC</td>
                                        <td>{number(s.maxDrawdown)} €</td>
                                    </tr>
                                ))}
                            </tbody>
                        </table>
                    </div>

                    <h3>Net P&L, marked to mid (€)</h3>
                    <div className="mm-chart mm-tall">
                        <ResponsiveContainer width="100%" height="100%">
                            <LineChart data={merged(result, "net")} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
                                <CartesianGrid vertical={false} stroke="var(--grid)" />
                                <XAxis dataKey="t" type="number" domain={["dataMin", "dataMax"]} tickFormatter={clock} minTickGap={50} stroke="var(--axis)" />
                                <YAxis width={56} tickFormatter={(value) => number(value, 1)} stroke="var(--axis)" />
                                <ReferenceLine y={0} stroke="var(--axis)" />
                                <Tooltip labelFormatter={(value) => moment(Number(value))}
                                    formatter={(value, key) => [`${signed(Number(value))} €`, label(key)]} />
                                {names.map(([name, color], index) => (
                                    <Line key={name} dataKey={`v${index}`} name={`v${index}`} stroke={color} dot={false} strokeWidth={2} isAnimationActive={false} />
                                ))}
                            </LineChart>
                        </ResponsiveContainer>
                    </div>
                    <Legend items={names} />

                    <div className="mm-columns">
                        <div>
                            <h3>Markout: value of a fill after t seconds (bps)</h3>
                            <div className="mm-chart">
                                <ResponsiveContainer width="100%" height="100%">
                                    <LineChart margin={{ top: 8, right: 8, left: 0, bottom: 0 }}
                                        data={result.strategies[0].markouts.map((m, row) => ({
                                            seconds: `${m.seconds} s`,
                                            ...Object.fromEntries(result.strategies.map((s, i) => [`v${i}`, s.markouts[row].bps])),
                                        }))}>
                                        <CartesianGrid vertical={false} stroke="var(--grid)" />
                                        <XAxis dataKey="seconds" padding={{ left: 20, right: 20 }} stroke="var(--axis)" />
                                        <YAxis width={56} tickFormatter={(value) => number(value, 1)} stroke="var(--axis)" />
                                        <ReferenceLine y={0} stroke="var(--axis)" />
                                        <Tooltip formatter={(value, key) => [`${signed(Number(value))} bps`, label(key)]} />
                                        {names.map(([name, color], index) => (
                                            <Line key={name} dataKey={`v${index}`} name={`v${index}`} stroke={color} strokeWidth={2}
                                                dot={{ r: 4, fill: color, stroke: "var(--bg)", strokeWidth: 2 }} isAnimationActive={false} />
                                        ))}
                                    </LineChart>
                                </ResponsiveContainer>
                            </div>
                            <p className="mm-note">
                                Below zero, the price moved against us after the fill: adverse selection costs more than the spread earns.
                            </p>
                        </div>
                        <div>
                            <h3>Inventory (BTC)</h3>
                            <div className="mm-chart">
                                <ResponsiveContainer width="100%" height="100%">
                                    <LineChart data={merged(result, "inventory")} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
                                        <CartesianGrid vertical={false} stroke="var(--grid)" />
                                        <XAxis dataKey="t" type="number" domain={["dataMin", "dataMax"]} tickFormatter={clock} minTickGap={50} stroke="var(--axis)" />
                                        <YAxis width={56} tickFormatter={(value) => number(value, 2)} stroke="var(--axis)" />
                                        <ReferenceLine y={0} stroke="var(--axis)" />
                                        <Tooltip labelFormatter={(value) => moment(Number(value))}
                                            formatter={(value, key) => [`${signed(Number(value), 4)} BTC`, label(key)]} />
                                        {names.map(([name, color], index) => (
                                            <Line key={name} type="stepAfter" dataKey={`v${index}`} name={`v${index}`} stroke={color} dot={false} strokeWidth={1.5} isAnimationActive={false} />
                                        ))}
                                    </LineChart>
                                </ResponsiveContainer>
                            </div>
                            <p className="mm-note">Same colours as above.</p>
                        </div>
                    </div>
                </>
            )}

            <h3>Run it with other settings</h3>
            <form className="mm-form" onSubmit={run}>
                {FIELDS.map((field) => (
                    <label key={field.key}>
                        {field.label}
                        <input type="number" required min={field.min} max={field.max} step="any"
                            value={parameters[field.key]} disabled={running !== ""}
                            onChange={(event) => setParameters({ ...parameters, [field.key]: event.target.value })} />
                    </label>
                ))}
                <button type="submit" disabled={running !== "" || !backendReady}>
                    {running ? "Running" : "Run on latest data"}
                </button>
            </form>
            {running && <p className="mm-note" role="status">{running}…</p>}
            {error && <p className="mm-warning" role="alert">{error}</p>}
        </section>
    );
}

function MarketMaking(props: Props) {
    useEffect(() => {
        const previous = document.title;
        document.title = "Market making on a Level-3 order book";
        return () => { document.title = previous; };
    }, []);

    return (
        <main className="mm">
            <nav className="mm-nav"><a href="#">Other experiments</a></nav>
            <header className="mm-header">
                <h1>Market making on a Level-3 order book</h1>
                <p className="mm-lead">
                    I record every public order on Bitstamp's BTC/EUR market and replay the recording, order by order,
                    to test market-making strategies. Because each order is visible, the simulation knows
                    its place in the queue instead of guessing it.
                </p>
            </header>

            <LiveSection {...props} />
            <Backtest {...props} />

            <section className="mm-section mm-method" aria-labelledby="mm-method">
                <h2 id="mm-method">Method and limits</h2>
                <dl>
                    <dt>When a quote fills</dt>
                    <dd>
                        A trade through the quote's price fills it, up to the traded size. A trade at its price fills it only if
                        the order that traded joined the queue later. A new resting order that would have crossed the quote also
                        fills it, which counts being picked off against the strategy.
                    </dd>
                    <dt>Latency</dt>
                    <dd>
                        Strategies decide every 200 ms. A quote takes effect, and the old one is withdrawn, only after the latency.
                        Quotes are post-only.
                    </dd>
                    <dt>Avellaneda–Stoikov</dt>
                    <dd>
                        Quotes are centred on a reservation price r = m − qγσ²τ, with half-spread γσ²τ/2 + ln(1 + γ/κ)/γ. A rolling
                        horizon τ replaces the fixed end time. Volatility σ and fill decay κ are estimated from past data only.
                    </dd>
                    <dt>Flow signal</dt>
                    <dd>
                        Recursive regression of the next 5-second return on book imbalance and recent signed trade flow.
                        The forecast shifts the reservation price.
                    </dd>
                    <dt>No look-ahead</dt>
                    <dd>The first ten minutes of each run only warm up the estimates. Nothing is fitted on later data.</dd>
                    <dt>What is missing</dt>
                    <dd>
                        Other traders do not react to the simulated quotes, so undercutting is free here and would not be in practice.
                        Hidden orders are invisible, remaining inventory is valued at mid, and results cover a single pair on a
                        single exchange.
                    </dd>
                </dl>
                <p><a href="https://github.com/Paul44444/FinanceWeb">Source code on GitHub</a></p>
            </section>
        </main>
    );
}

export default MarketMaking;
