import { useEffect, useState } from 'react';
import { LiveGraph, type SweepResponse } from './components/LiveGraph';
import './App.css';

type Domain = 'real' | 'positive' | 'complex';

interface VerifyResponse {
  valid: boolean;
  kind: string;
  domain: Domain;
  voice_summary: string;
  counterexample: Record<string, string> | null;
  dropped_roots?: string | null;
  extraneous_roots?: string | null;
  hazards: { message: string }[];
}

export default function App() {
  const [domain, setDomain] = useState<Domain>('real');

  // Pane 1: Watchdog
  const [before, setBefore] = useState('(x^2 - 9) / (x - 3)');
  const [after, setAfter] = useState('x + 3');
  const [verifyRes, setVerifyRes] = useState<VerifyResponse | null>(null);
  const [verifyErr, setVerifyErr] = useState<string | null>(null);

  // Pane 2 & 3: Sweep + Graph
  const [expr, setExpr] = useState('a * x^2 / (x - b)');
  const [paramA, setParamA] = useState(1);
  const [paramB, setParamB] = useState(2);
  const [sweepRes, setSweepRes] = useState<SweepResponse | null>(null);
  const [sweepErr, setSweepErr] = useState<string | null>(null);

  async function runVerify() {
    setVerifyErr(null);
    try {
      const res = await fetch('/api/v1/watchdog/verify-step', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ before, after, domain }),
      });
      const json = await res.json();
      if (!res.ok) throw new Error(json.detail || 'Verify failed');
      setVerifyRes(json);
    } catch (e) {
      setVerifyErr(e instanceof Error ? e.message : 'Error');
      setVerifyRes(null);
    }
  }

  useEffect(() => {
    const t = setTimeout(async () => {
      setSweepErr(null);
      try {
        const res = await fetch('/api/v1/examples/sweep', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            expression: expr,
            variable: 'x',
            start: -5,
            end: 5,
            steps: 41,
            params: { a: paramA, b: paramB },
            domain,
          }),
        });
        const json = await res.json();
        if (!res.ok) throw new Error(json.detail || 'Sweep failed');
        setSweepRes(json);
      } catch (e) {
        setSweepErr(e instanceof Error ? e.message : 'Error');
      }
    }, 120);
    return () => clearTimeout(t);
  }, [expr, paramA, paramB, domain]);

  return (
    <div className="shell">
      <header className="topbar">
        <strong>Axiom Studio · Stage 2</strong>
        <div className="domains">
          {(['real', 'positive', 'complex'] as Domain[]).map((d) => (
            <button
              key={d}
              className={domain === d ? 'active' : ''}
              onClick={() => setDomain(d)}
            >
              {d}
            </button>
          ))}
        </div>
      </header>

      <main className="grid">
        {/* Pane 1: Watchdog */}
        <section className="pane">
          <h3>1. Watchdog Auditor</h3>
          <label>
            Before
            <input value={before} onChange={(e) => setBefore(e.target.value)} />
          </label>
          <label>
            After
            <input value={after} onChange={(e) => setAfter(e.target.value)} />
          </label>
          <button className="btn" onClick={runVerify}>Audit Step</button>

          {verifyErr && <div className="err">{verifyErr}</div>}

          {verifyRes && (
            <div className={`card ${verifyRes.valid ? 'ok' : 'fail'}`}>
              <strong>{verifyRes.valid ? 'VERIFIED' : 'ERROR'}</strong>
              <p>{verifyRes.voice_summary}</p>
              {verifyRes.counterexample && (
                <div>Counterexample: {JSON.stringify(verifyRes.counterexample)}</div>
              )}
              {verifyRes.dropped_roots && (
                <div>Dropped roots: {verifyRes.dropped_roots}</div>
              )}
              {verifyRes.hazards.map((h, i) => (
                <div key={i} className="warn">⚠ {h.message}</div>
              ))}
            </div>
          )}
        </section>

        {/* Pane 2: Example Runner */}
        <section className="pane">
          <h3>2. Example Runner</h3>
          <label>
            Expression (uses x, a, b)
            <input value={expr} onChange={(e) => setExpr(e.target.value)} />
          </label>
          <label>
            a = {paramA}
            <input type="range" min={-5} max={5} step={0.5} value={paramA} onChange={(e) => setParamA(Number(e.target.value))} />
          </label>
          <label>
            b = {paramB}
            <input type="range" min={-4} max={4} step={0.5} value={paramB} onChange={(e) => setParamB(Number(e.target.value))} />
          </label>

          {sweepErr && <div className="err">{sweepErr}</div>}

          {sweepRes && (
            <div className="table-box">
              <table>
                <thead>
                  <tr>
                    <th>x</th>
                    <th>y</th>
                    {domain === 'complex' && <th>im</th>}
                    <th>status</th>
                  </tr>
                </thead>
                <tbody>
                  {sweepRes.points.map((p, i) => (
                    <tr key={i} className={p.status === 'error' ? 'row-err' : ''}>
                      <td>{p.x}</td>
                      <td>{p.y ?? '—'}</td>
                      {domain === 'complex' && <td>{p.im ?? '—'}</td>}
                      <td>{p.status}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </section>

        {/* Pane 3: Live Graph */}
        <section className="pane">
          <h3>3. Live Variation Graph</h3>
          <LiveGraph data={sweepRes} />
          {sweepRes?.hazards.map((h, i) => (
            <div key={i} className="warn">⚠ {h.message}</div>
          ))}
        </section>
      </main>
    </div>
  );
}
