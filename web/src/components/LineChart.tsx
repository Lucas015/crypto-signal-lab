"use client";

import { useMemo, useState } from "react";
import { useSize } from "./useSize";

export interface SeriesSpec<T> {
  key: string;
  label: string;
  color: string;
  value: (point: T) => number | null;
  /** Dashed = context/reference rather than a peer series. */
  dashed?: boolean;
}

interface Props<T> {
  data: readonly T[];
  x: (point: T) => number;
  series: readonly SeriesSpec<T>[];
  height?: number;
  yFormat?: (value: number) => string;
  xFormat?: (value: number) => string;
  tooltipFormat?: (value: number) => string;
  /** Draw a horizontal rule, e.g. break-even at 1.0. */
  baseline?: number;
  yLabel?: string;
}

const PAD = { top: 10, right: 96, bottom: 26, left: 46 };
const TICKS_Y = 5;
const TICKS_X = 5;

/**
 * Multi-series time-series line chart.
 *
 * One y-axis, always. Two measures of different scale get two charts, never a
 * second axis — a dual-axis chart lets the author choose where the lines cross,
 * which makes it a rhetorical device rather than a measurement.
 *
 * Every series is direct-labelled at its right end. That removes the
 * colour-to-name lookup a legend imposes, and it means identity survives for a
 * reader who cannot separate two of the hues.
 */
export function LineChart<T>({
  data,
  x,
  series,
  height = 280,
  yFormat = (v) => v.toFixed(2),
  xFormat,
  tooltipFormat,
  baseline,
  yLabel,
}: Props<T>) {
  const { ref, width } = useSize<HTMLDivElement>();
  const [hover, setHover] = useState<number | null>(null);

  const plotWidth = Math.max(width - PAD.left - PAD.right, 10);
  const plotHeight = Math.max(height - PAD.top - PAD.bottom, 10);

  const model = useMemo(() => {
    if (data.length === 0) return null;

    const xs = data.map(x);
    const xMin = Math.min(...xs);
    const xMax = Math.max(...xs);

    let yMin = Infinity;
    let yMax = -Infinity;
    for (const point of data) {
      for (const s of series) {
        const v = s.value(point);
        if (v === null || !Number.isFinite(v)) continue;
        if (v < yMin) yMin = v;
        if (v > yMax) yMax = v;
      }
    }
    if (baseline !== undefined) {
      yMin = Math.min(yMin, baseline);
      yMax = Math.max(yMax, baseline);
    }
    if (!Number.isFinite(yMin) || !Number.isFinite(yMax)) return null;

    // Pad the range by 6% so lines never graze the frame, and guard the
    // degenerate case where every value is identical.
    const span = yMax - yMin || Math.abs(yMax) || 1;
    yMin -= span * 0.06;
    yMax += span * 0.06;

    return { xs, xMin, xMax, yMin, yMax };
  }, [data, x, series, baseline]);

  if (!model || width === 0) {
    // Reserve the height so the page does not jump when the chart appears.
    return <div ref={ref} className="chart-wrap" style={{ height }} />;
  }

  const { xs, xMin, xMax, yMin, yMax } = model;
  const sx = (v: number) =>
    PAD.left + (xMax === xMin ? plotWidth / 2 : ((v - xMin) / (xMax - xMin)) * plotWidth);
  const sy = (v: number) => PAD.top + plotHeight - ((v - yMin) / (yMax - yMin)) * plotHeight;

  const yTicks = niceTicks(yMin, yMax, TICKS_Y);
  const xTicks = Array.from({ length: TICKS_X }, (_, i) =>
    xMin + ((xMax - xMin) * i) / (TICKS_X - 1),
  );

  const paths = series.map((s) => {
    let d = "";
    let open = false;
    data.forEach((point, i) => {
      const v = s.value(point);
      const px = sx(xs[i]!);
      if (v === null || !Number.isFinite(v)) {
        open = false; // gap rather than a straight line through missing data
        return;
      }
      d += `${open ? "L" : "M"}${px.toFixed(1)},${sy(v).toFixed(1)}`;
      open = true;
    });
    return { spec: s, d };
  });

  const hoverIndex = hover === null ? null : nearestIndex(xs, hover);
  const hoverPoint = hoverIndex === null ? null : data[hoverIndex];
  const hoverX = hoverIndex === null ? null : sx(xs[hoverIndex]!);

  const onMove = (event: React.MouseEvent<SVGSVGElement>) => {
    const rect = event.currentTarget.getBoundingClientRect();
    const px = event.clientX - rect.left;
    if (px < PAD.left || px > PAD.left + plotWidth) {
      setHover(null);
      return;
    }
    setHover(xMin + ((px - PAD.left) / plotWidth) * (xMax - xMin));
  };

  const fmtTip = tooltipFormat ?? yFormat;
  const fmtX = xFormat ?? ((v) => new Date(v).toLocaleDateString());

  return (
    <div ref={ref} className="chart-wrap">
      <svg
        width={width}
        height={height}
        role="img"
        aria-label={`Line chart: ${series.map((s) => s.label).join(", ")}`}
        onMouseMove={onMove}
        onMouseLeave={() => setHover(null)}
      >
        {/* Horizontal hairlines only — vertical gridlines add noise on a time axis */}
        {yTicks.map((t) => (
          <g key={t}>
            <line
              x1={PAD.left}
              x2={PAD.left + plotWidth}
              y1={sy(t)}
              y2={sy(t)}
              stroke="var(--grid)"
              strokeWidth={1}
            />
            <text
              x={PAD.left - 8}
              y={sy(t)}
              textAnchor="end"
              dominantBaseline="middle"
              fontSize={11}
              fill="var(--ink-muted)"
            >
              {yFormat(t)}
            </text>
          </g>
        ))}

        {baseline !== undefined && (
          <line
            x1={PAD.left}
            x2={PAD.left + plotWidth}
            y1={sy(baseline)}
            y2={sy(baseline)}
            stroke="var(--axis)"
            strokeWidth={1}
          />
        )}

        {xTicks.map((t, i) => (
          <text
            key={t}
            x={sx(t)}
            y={height - 8}
            textAnchor={i === 0 ? "start" : i === xTicks.length - 1 ? "end" : "middle"}
            fontSize={11}
            fill="var(--ink-muted)"
          >
            {fmtX(t)}
          </text>
        ))}

        {hoverX !== null && (
          <line
            x1={hoverX}
            x2={hoverX}
            y1={PAD.top}
            y2={PAD.top + plotHeight}
            stroke="var(--axis)"
            strokeWidth={1}
          />
        )}

        {paths.map(({ spec, d }) => (
          <path
            key={spec.key}
            d={d}
            fill="none"
            stroke={spec.color}
            strokeWidth={spec.dashed ? 1.6 : 2}
            strokeDasharray={spec.dashed ? "5 4" : undefined}
            strokeLinejoin="round"
            strokeLinecap="round"
          />
        ))}

        {/* Direct labels at the right end, nudged apart so they cannot collide */}
        {labelPositions(series, data, sy).map(({ spec, y }) => (
          <text
            key={spec.key}
            x={PAD.left + plotWidth + 8}
            y={y}
            dominantBaseline="middle"
            fontSize={11.5}
            fontWeight={600}
            fill={spec.color}
          >
            {spec.label}
          </text>
        ))}

        {hoverPoint &&
          hoverX !== null &&
          series.map((s) => {
            const v = s.value(hoverPoint);
            if (v === null || !Number.isFinite(v)) return null;
            return (
              <circle
                key={s.key}
                cx={hoverX}
                cy={sy(v)}
                r={4}
                fill={s.color}
                /* 2px surface ring keeps overlapping marks separable */
                stroke="var(--surface)"
                strokeWidth={2}
              />
            );
          })}

        {yLabel && (
          <text
            x={PAD.left - 8}
            y={PAD.top - 2}
            textAnchor="end"
            fontSize={10}
            fill="var(--ink-muted)"
          >
            {yLabel}
          </text>
        )}
      </svg>

      {hoverPoint && hoverX !== null && (
        <div
          className="tooltip"
          style={{
            left: clamp(hoverX, 90, Math.max(width - 90, 90)),
            top: PAD.top + 4,
          }}
        >
          <div className="tiny muted" style={{ marginBottom: 4 }}>
            {fmtX(x(hoverPoint))}
          </div>
          {series.map((s) => (
            <div key={s.key} className="tooltip-row">
              <span className="tooltip-key">
                <span className="swatch" style={{ background: s.color, marginRight: 0 }} />
                {s.label}
              </span>
              <span className="tooltip-val">
                {(() => {
                  const v = s.value(hoverPoint);
                  return v === null || !Number.isFinite(v) ? "—" : fmtTip(v);
                })()}
              </span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

/** Place right-end labels at each series' final value, pushed apart if too close. */
function labelPositions<T>(
  series: readonly SeriesSpec<T>[],
  data: readonly T[],
  sy: (v: number) => number,
) {
  const MIN_GAP = 14;
  const placed = series
    .map((spec) => {
      for (let i = data.length - 1; i >= 0; i--) {
        const v = spec.value(data[i]!);
        if (v !== null && Number.isFinite(v)) return { spec, y: sy(v) };
      }
      return null;
    })
    .filter((p): p is { spec: SeriesSpec<T>; y: number } => p !== null)
    .sort((a, b) => a.y - b.y);

  for (let i = 1; i < placed.length; i++) {
    const previous = placed[i - 1]!;
    const current = placed[i]!;
    if (current.y - previous.y < MIN_GAP) current.y = previous.y + MIN_GAP;
  }
  return placed;
}

/** Binary search for the closest x. Linear scan would be fine at these sizes,
 * but hover fires on every mousemove and the data is already sorted. */
function nearestIndex(xs: readonly number[], target: number): number {
  let lo = 0;
  let hi = xs.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid]! < target) lo = mid;
    else hi = mid;
  }
  return Math.abs(xs[lo]! - target) <= Math.abs(xs[hi]! - target) ? lo : hi;
}

/** Ticks at 1/2/5×10ⁿ, so labels read as round numbers. */
function niceTicks(min: number, max: number, count: number): number[] {
  const raw = (max - min) / Math.max(count - 1, 1);
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  const normalised = raw / magnitude;
  const step =
    (normalised >= 5 ? 5 : normalised >= 2 ? 2 : 1) * magnitude;

  const ticks: number[] = [];
  for (let t = Math.ceil(min / step) * step; t <= max + step * 1e-9; t += step) {
    // Re-round to kill float drift like 1.7000000000000002
    ticks.push(Number(t.toFixed(10)));
  }
  return ticks;
}

function clamp(value: number, min: number, max: number) {
  return Math.min(Math.max(value, min), max);
}
