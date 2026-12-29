import { useEffect, useRef } from 'react';
import Plotly from 'plotly.js-dist-min';

export interface SweepPoint {
  x: number;
  y: number | null;
  im?: number;
  status: 'ok' | 'error';
}

export interface SweepResponse {
  expression: string;
  variable: string;
  domain: 'real' | 'positive' | 'complex';
  hazards: { message: string }[];
  anomalies: { x: number; reason: string }[];
  points: SweepPoint[];
}

export function LiveGraph({ data }: { data: SweepResponse | null }) {
  const ref = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el || !data) return;

    const traces: Record<string, unknown>[] = [
      {
        x: data.points.map((p) => p.x),
        y: data.points.map((p) => (p.status === 'ok' ? p.y : null)),
        type: 'scatter',
        mode: 'lines+markers',
        name: data.domain === 'complex' ? 'Re(y)' : 'f(x)',
        connectgaps: false,
        line: { color: '#38bdf8', width: 2 },
      },
    ];

    if (data.domain === 'complex') {
      traces.push({
        x: data.points.map((p) => p.x),
        y: data.points.map((p) => (p.status === 'ok' ? (p.im ?? 0) : null)),
        type: 'scatter',
        mode: 'lines+markers',
        name: 'Im(y)',
        connectgaps: false,
        line: { color: '#c084fc', dash: 'dot', width: 2 },
      });
    }

    if (data.anomalies.length > 0) {
      traces.push({
        x: data.anomalies.map((a) => a.x),
        y: data.anomalies.map(() => 0),
        text: data.anomalies.map((a) => a.reason),
        type: 'scatter',
        mode: 'markers',
        name: 'Hazard / Error',
        marker: { color: '#f87171', size: 10, symbol: 'x' },
      });
    }

    void Plotly.react(
      el,
      traces,
      {
        paper_bgcolor: '#0f172a',
        plot_bgcolor: '#0f172a',
        font: { color: '#e2e8f0' },
        margin: { t: 24, r: 16, b: 38, l: 42 },
        xaxis: { title: data.variable, gridcolor: '#1e293b' },
        yaxis: { title: 'y', gridcolor: '#1e293b' },
        legend: { orientation: 'h', y: 1.12 },
      },
      { responsive: true, displaylogo: false }
    );

    return () => Plotly.purge(el);
  }, [data]);

  if (!data) return <p style={{ color: '#94a3b8' }}>Waiting for sweep data...</p>;
  return <div ref={ref} style={{ width: '100%', minHeight: 360 }} />;
}
