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

export interface OverlayCurve {
  id: string;
  label: string;
  points: SweepPoint[];
  color: string;
  dash?: 'solid' | 'dot' | 'dash';
}

export interface SeparatingPoint {
  x: number;
  spread: number;
  region: 'interior' | 'extrapolation';
  predictions: { id: string; family: string; y: number }[];
}

interface LiveGraphProps {
  mode: 'sweep' | 'family';
  sweepData: SweepResponse | null;
  overlayCurves?: OverlayCurve[];
  pinchPoints?: { x: number; y: number }[];
  separatingPoint?: SeparatingPoint | null;
  variable?: string;
}

export function LiveGraph({
  mode,
  sweepData,
  overlayCurves = [],
  pinchPoints = [],
  separatingPoint = null,
  variable = 'x',
}: LiveGraphProps) {
  const ref = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;

    const traces: Record<string, unknown>[] = [];
    const shapes: Record<string, unknown>[] = [];
    const xTitle = mode === 'sweep' ? (sweepData?.variable ?? variable) : variable;

    if (mode === 'sweep' && sweepData) {
      traces.push({
        x: sweepData.points.map((p) => p.x),
        y: sweepData.points.map((p) => (p.status === 'ok' ? p.y : null)),
        type: 'scatter',
        mode: 'lines+markers',
        name: sweepData.domain === 'complex' ? 'Re(y)' : 'f(x)',
        connectgaps: false,
        line: { color: '#38bdf8', width: 2 },
      });

      if (sweepData.domain === 'complex') {
        traces.push({
          x: sweepData.points.map((p) => p.x),
          y: sweepData.points.map((p) => (p.status === 'ok' ? (p.im ?? 0) : null)),
          type: 'scatter',
          mode: 'lines+markers',
          name: 'Im(y)',
          connectgaps: false,
          line: { color: '#c084fc', dash: 'dot', width: 2 },
        });
      }

      if (sweepData.anomalies.length > 0) {
        traces.push({
          x: sweepData.anomalies.map((a) => a.x),
          y: sweepData.anomalies.map(() => 0),
          text: sweepData.anomalies.map((a) => a.reason),
          type: 'scatter',
          mode: 'markers',
          name: 'Hazard / Error',
          marker: { color: '#f87171', size: 10, symbol: 'x' },
        });
      }
    }

    if (mode === 'family') {
      for (const curve of overlayCurves) {
        traces.push({
          x: curve.points.map((p) => p.x),
          y: curve.points.map((p) => (p.status === 'ok' ? p.y : null)),
          type: 'scatter',
          mode: 'lines',
          name: curve.label,
          connectgaps: false,
          line: { color: curve.color, width: 2.2, dash: curve.dash ?? 'solid' },
        });
      }

      if (pinchPoints.length > 0) {
        traces.push({
          x: pinchPoints.map((p) => p.x),
          y: pinchPoints.map((p) => p.y),
          type: 'scatter',
          mode: 'markers',
          name: 'Input Nodes',
          marker: {
            color: '#f8fafc',
            size: 9,
            symbol: 'diamond',
            line: { color: '#020617', width: 1.5 },
          },
        });
      }

      if (separatingPoint) {
        shapes.push({
          type: 'line',
          x0: separatingPoint.x,
          x1: separatingPoint.x,
          y0: 0,
          y1: 1,
          yref: 'paper',
          line: { color: '#fbbf24', width: 1.5, dash: 'dash' },
        });

        traces.push({
          x: separatingPoint.predictions.map(() => separatingPoint.x),
          y: separatingPoint.predictions.map((p) => p.y),
          text: separatingPoint.predictions.map((p) => `${p.family}: ${p.y}`),
          type: 'scatter',
          mode: 'markers',
          name: `Test x* = ${separatingPoint.x}`,
          marker: { color: '#fbbf24', size: 8, symbol: 'circle-open' },
          hovertemplate: '%{text}<extra></extra>',
        });
      }
    }

    void Plotly.react(
      el,
      traces,
      {
        paper_bgcolor: '#0f172a',
        plot_bgcolor: '#0f172a',
        font: { color: '#e2e8f0', size: 11 },
        margin: { t: 28, r: 16, b: 40, l: 46 },
        xaxis: { title: xTitle, gridcolor: '#1e293b', zerolinecolor: '#475569' },
        yaxis: { title: 'y', gridcolor: '#1e293b', zerolinecolor: '#475569' },
        legend: { orientation: 'h', y: -0.2 },
        shapes,
      },
      { responsive: true, displaylogo: false }
    );
  }, [mode, sweepData, overlayCurves, pinchPoints, separatingPoint, variable]);

  useEffect(() => {
    const el = ref.current;
    return () => {
      if (el) Plotly.purge(el);
    };
  }, []);

  if (mode === 'sweep' && !sweepData) {
    return <p className="muted">Waiting for sweep data...</p>;
  }
  if (mode === 'family' && overlayCurves.length === 0 && pinchPoints.length === 0) {
    return <p className="muted">Discover a curve family in Pane 2 to compare plots.</p>;
  }

  return <div ref={ref} style={{ width: '100%', minHeight: 420, flex: 1 }} />;
}
