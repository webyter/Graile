interface SparklineProps {
  values: number[];
  width?: number;
  height?: number;
  label?: string;
}

// A plain SVG polyline: no charting dependency, and it draws the numbers it
// is given rather than smoothing them into something the data is not.
export function Sparkline({ values, width = 260, height = 56, label }: SparklineProps) {
  const usable = values.filter((value) => Number.isFinite(value));
  if (usable.length < 2) {
    return <p className="muted">{label ? `${label}: ` : ""}not enough points yet</p>;
  }
  const minimum = Math.min(...usable);
  const maximum = Math.max(...usable);
  const span = maximum - minimum || 1;
  const points = usable
    .map((value, index) => {
      const x = (index / (usable.length - 1)) * width;
      const y = height - ((value - minimum) / span) * height;
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(" ");
  return (
    <figure className="sparkline">
      <svg viewBox={`0 0 ${width} ${height}`} role="img" aria-label={label ?? "metric over time"}>
        <polyline points={points} fill="none" stroke="currentColor" strokeWidth="1.5" />
      </svg>
      <figcaption className="muted">
        {label ? `${label}: ` : ""}
        {minimum.toFixed(3)} → {maximum.toFixed(3)}
      </figcaption>
    </figure>
  );
}
