import { useEffect, useRef, useState } from "react";
import type { PointerEvent } from "react";

export interface HeatmapColumn {
    t: number;
    mid: number;
    base: number;
    bins: number[];
    trades: [number, number, number, number][];
}

interface Props {
    columns: HeatmapColumn[];
    binSize: number;
}

const HEIGHT = 340;
const AXIS = 64;
const FOOT = 22;
const MIN_SPAN_MS = 2 * 60 * 1000;

function hexToRgb(value: string) {
    const hex = value.trim().slice(1);
    return [0, 2, 4].map((i) => parseInt(hex.slice(i, i + 2), 16));
}

function OrderBookHeatmap({ columns, binSize }: Props) {
    const canvas = useRef<HTMLCanvasElement>(null);
    const [width, setWidth] = useState(0);
    const [dark, setDark] = useState(() => matchMedia("(prefers-color-scheme: dark)").matches);
    const [hover, setHover] = useState<{ x: number; y: number } | null>(null);

    useEffect(() => {
        const element = canvas.current?.parentElement;
        if (!element) return;
        const observer = new ResizeObserver(([entry]) => setWidth(Math.floor(entry.contentRect.width)));
        observer.observe(element);
        const query = matchMedia("(prefers-color-scheme: dark)");
        const theme = () => setDark(query.matches);
        query.addEventListener("change", theme);
        return () => {
            observer.disconnect();
            query.removeEventListener("change", theme);
        };
    }, []);

    const last = columns[columns.length - 1];
    const end = last?.t ?? 0;
    const start = Math.min(columns[0]?.t ?? 0, end - MIN_SPAN_MS);
    // Cover the whole price path, with the book around it.
    const margin = ((last?.bins.length ?? 1) * binSize) / 2 * 0.8;
    const low = Math.min(...columns.map((column) => column.mid)) - margin;
    const high = Math.max(...columns.map((column) => column.mid)) + margin;
    const plotWidth = Math.max(1, width - AXIS);
    const plotHeight = HEIGHT - FOOT;
    const x = (t: number) => ((t - start) / Math.max(1, end - start)) * plotWidth;
    const y = (price: number) => plotHeight - ((price - low) / (high - low)) * plotHeight;

    useEffect(() => {
        const element = canvas.current;
        const context = element?.getContext("2d");
        if (!element || !context || !width || !last) return;
        const ratio = window.devicePixelRatio || 1;
        element.width = width * ratio;
        element.height = HEIGHT * ratio;
        context.setTransform(ratio, 0, 0, ratio, 0, 0);
        context.clearRect(0, 0, width, HEIGHT);

        const style = getComputedStyle(element);
        const css = (name: string) => style.getPropertyValue(name).trim();
        const from = hexToRgb(css("--heat-low"));
        const to = hexToRgb(css("--heat-high"));
        const sorted = columns.flatMap((c) => c.bins).filter((v) => v > 0).sort((a, b) => a - b);
        const top = sorted[Math.floor(sorted.length * 0.97)] || 1;

        context.save();
        context.beginPath();
        context.rect(0, 0, plotWidth, plotHeight);
        context.clip();
        const cell = (binSize / (high - low)) * plotHeight;
        columns.forEach((column, index) => {
            const left = x(column.t);
            // Leave a hole where the feed was interrupted.
            const next = columns[index + 1]?.t ?? column.t + 2000;
            const right = x(Math.min(next, column.t + 6000));
            column.bins.forEach((value, bin) => {
                if (value <= 0) return;
                const share = Math.sqrt(Math.min(1, value / top));
                context.fillStyle = `rgb(${from.map((f, i) => Math.round(f + (to[i] - f) * share)).join(",")})`;
                context.fillRect(left, y(column.base + (bin + 1) * binSize), Math.max(1, right - left + 0.5), cell + 0.5);
            });
        });

        context.strokeStyle = css("--text-h");
        context.lineWidth = 2;
        context.beginPath();
        columns.forEach((column, index) => {
            const gap = index > 0 && column.t - columns[index - 1].t > 6000;
            if (index === 0 || gap) context.moveTo(x(column.t), y(column.mid));
            else context.lineTo(x(column.t), y(column.mid));
        });
        context.stroke();

        columns.flatMap((c) => c.trades).forEach(([t, price, amount, taker]) => {
            context.beginPath();
            context.arc(x(t), y(price), Math.min(11, 3 + 9 * Math.sqrt(amount)), 0, 2 * Math.PI);
            context.fillStyle = css(taker === 0 ? "--s3" : "--s2");
            context.fill();
            context.strokeStyle = css("--bg");
            context.lineWidth = 1.5;
            context.stroke();
        });
        context.restore();

        context.fillStyle = css("--text");
        context.font = "12px system-ui, sans-serif";
        context.textBaseline = "middle";
        for (let price = Math.ceil(low / 50) * 50; price < high; price += 50) {
            if (y(price) < 8 || y(price) > plotHeight - 8) continue;
            context.fillText(price.toLocaleString("en-GB"), plotWidth + 8, y(price));
        }
        const minutes = end - start > 5 * 60 * 1000 ? 3 : 1;
        for (let t = Math.ceil(start / (minutes * 60000)) * minutes * 60000; t < end; t += minutes * 60000) {
            if (x(t) < 20 || x(t) > plotWidth - 20) continue;
            const text = new Date(t).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
            context.fillText(text, x(t) - context.measureText(text).width / 2, plotHeight + FOOT / 2 + 2);
        }
    }, [columns, width, dark, binSize]);

    function move(event: PointerEvent<HTMLCanvasElement>) {
        const box = event.currentTarget.getBoundingClientRect();
        const point = { x: event.clientX - box.left, y: event.clientY - box.top };
        setHover(point.x < plotWidth && point.y < plotHeight ? point : null);
    }

    let tip = null;
    if (hover && last) {
        const t = start + (hover.x / plotWidth) * (end - start);
        const column = columns.reduce((a, b) => (Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a));
        const price = low + (1 - hover.y / plotHeight) * (high - low);
        const bin = Math.floor((price - column.base) / binSize);
        const floor = column.base + bin * binSize;
        if (column.bins[bin] !== undefined && Math.abs(column.t - t) < 6000) {
            tip = `${new Date(column.t).toLocaleTimeString("en-GB")}, €${floor.toLocaleString("en-GB")} to €${(floor + binSize).toLocaleString("en-GB")}: ${column.bins[bin].toFixed(2)} BTC`;
        }
    }

    return (
        <figure className="mm-heatmap">
            <div>
                <canvas ref={canvas} style={{ width: "100%", height: HEIGHT }} role="img"
                    aria-label="Heatmap of resting order volume by price over time, with the mid price and trades"
                    onPointerMove={move} onPointerLeave={() => setHover(null)} />
                {hover && tip && (
                    <span className="mm-tip" style={{
                        top: hover.y + 14,
                        ...(hover.x > plotWidth / 2 ? { right: width - hover.x + 12 } : { left: hover.x + 12 }),
                    }}>{tip}</span>
                )}
            </div>
            <figcaption className="mm-legend">
                <span><i className="ramp" />Less to more volume</span>
                <span><i className="line" />Mid price</span>
                <span><i style={{ background: "var(--s3)" }} />Buyer took liquidity</span>
                <span><i style={{ background: "var(--s2)" }} />Seller took liquidity</span>
            </figcaption>
        </figure>
    );
}

export default OrderBookHeatmap;
