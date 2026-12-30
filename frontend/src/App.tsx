import { useEffect, useMemo, useRef, useState, type FormEvent } from 'react';
import {
  LiveGraph,
  type OverlayCurve,
  type SeparatingPoint,
  type SweepResponse,
} from './components/LiveGraph';
import './App.css';

type Domain = 'real' | 'positive' | 'complex';
type Pane2Tab = 'sweep' | 'family';

interface Hazard {
  message: string;
}

interface VerifyResponse {
  valid: boolean;
  kind: string;
  domain: Domain;
  voice_summary: string;
  counterexample: Record<string, string> | null;
  dropped_roots?: string | null;
  extraneous_roots?: string | null;
  hazards: Hazard[];
}

interface CandidateCurve {
  id: string;
  family: string;
  formula: string;
  exact: boolean;
  max_error: number;
  matched_points: number;
  complexity: number;
  hazards: Hazard[];
}

interface GeneralizedVariant {
  id: string;
  label: string;
  param: string;
  formula: string;
}

interface DiscoverResponse {
  found: boolean;
  unique: boolean;
  exact: boolean;
  input_points: { x: number; y: number }[];
  sequence_hint: string | null;
  candidates: CandidateCurve[];
  generalized_family: {
    param: string;
    base_formula: string;
    nodal_formula: string;
    general_formula: string;
    variants: GeneralizedVariant[];
  } | null;
  separating_point: SeparatingPoint | null;
  voice_summary: string;
}

interface CommandResponse {
  understood: boolean;
  intent: string;
  parser: string;
  updates: {
    domain?: Domain;
    before?: string;
    after?: string;
    expression?: string;
    params?: { a?: number; b?: number };
    k?: number;
    pane2_tab?: Pane2Tab;
    select_all?: boolean;
  };
  verify_result: VerifyResponse | null;
  sweep_result: SweepResponse | null;
  discover_result: DiscoverResponse | null;
  voice_summary: string;
}

interface SpeechRecognitionResultLike {
  readonly 0: { readonly transcript: string };
}
interface SpeechRecognitionEventLike {
  readonly results: { readonly 0: SpeechRecognitionResultLike };
}
interface SpeechRecognitionErrorEventLike {
  readonly error: string;
}
interface SpeechRecognitionLike {
  lang: string;
  interimResults: boolean;
  maxAlternatives: number;
  onresult: ((ev: SpeechRecognitionEventLike) => void) | null;
  onerror: ((ev: SpeechRecognitionErrorEventLike) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}
type SpeechRecognitionCtor = new () => SpeechRecognitionLike;

const PALETTE = [
  '#38bdf8',
  '#f472b6',
  '#4ade80',
  '#fb923c',
  '#a78bfa',
  '#2dd4bf',
  '#facc15',
  '#f87171',
];

const PRESETS: Record<string, { label: string; text: string; variable: string }> = {
  expPoly: {
    label: 'Exp vs Poly',
    variable: 'x',
    text: '0, 3\n1, 6\n2, 12\n3, 24\n4, 48',
  },
  rational: {
    label: 'Rational Hole',
    variable: 'x',
    text: '-2, -1\n-1, -0.333333\n0, 0\n1, -1\n3, 9\n4, 8\n5, 8.333333',
  },
  trig: {
    label: 'Trig Alias',
    variable: 'x',
    text: '0, 1\n1.570796, 3\n3.141593, 1\n4.712389, -1\n6.283185, 1',
  },
};

const QUICK_COMMANDS = [
  'what if a becomes negative 2 and b is 3',
  'check if x^2 = 4 gives x = 2',
  'switch to complex and plot sqrt(x)',
  'curve family for (0,3) (1,6) (2,12) (3,24) (4,48)',
];

function parsePointsText(text: string): { x: number; y: number; status: 'ok' }[] {
  const rows = text
    .split(/[\n;]+/)
    .map((line) => line.trim())
    .filter(Boolean);

  const parsed: { x: number; y: number; status: 'ok' }[] = [];
  for (const row of rows) {
    const cleaned = row.replace(/[()]/g, '');
    const parts = cleaned.split(/[,\s]+/).filter(Boolean);
    if (parts.length < 2) {
      throw new Error(`Invalid point "${row}". Use "x, y" per line.`);
    }
    const x = Number(parts[0]);
    const y = Number(parts[1]);
    if (!Number.isFinite(x) || !Number.isFinite(y)) {
      throw new Error(`Non-numeric point "${row}".`);
    }
    parsed.push({ x, y, status: 'ok' });
  }
  return parsed;
}

function getSpeechCtor(): SpeechRecognitionCtor | null {
  if (typeof window === 'undefined') return null;
  const win = window as unknown as {
    SpeechRecognition?: SpeechRecognitionCtor;
    webkitSpeechRecognition?: SpeechRecognitionCtor;
  };
  return win.SpeechRecognition ?? win.webkitSpeechRecognition ?? null;
}

export default function App() {
  const [domain, setDomain] = useState<Domain>('real');
  const [pane2Tab, setPane2Tab] = useState<Pane2Tab>('sweep');

  // Pane 1: Watchdog
  const [before, setBefore] = useState('(x^2 - 9) / (x - 3)');
  const [after, setAfter] = useState('x + 3');
  const [verifyRes, setVerifyRes] = useState<VerifyResponse | null>(null);
  const [verifyErr, setVerifyErr] = useState<string | null>(null);

  // Pane 2a: Sweep
  const [expr, setExpr] = useState('a * x^2 / (x - b)');
  const [paramA, setParamA] = useState(1);
  const [paramB, setParamB] = useState(2);
  const [sweepRes, setSweepRes] = useState<SweepResponse | null>(null);
  const [sweepErr, setSweepErr] = useState<string | null>(null);

  // Pane 2b: Curve Family Explorer
  const [pointsText, setPointsText] = useState(PRESETS.expPoly.text);
  const [familyVar, setFamilyVar] = useState('x');
  const [discoverRes, setDiscoverRes] = useState<DiscoverResponse | null>(null);
  const [discoverErr, setDiscoverErr] = useState<string | null>(null);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [paramK, setParamK] = useState(0.05);
  const [overlayCurves, setOverlayCurves] = useState<OverlayCurve[]>([]);
  const [overlayErr, setOverlayErr] = useState<string | null>(null);

  // Stage 4: Voice & What-If Command Bar
  const [commandText, setCommandText] = useState('');
  const [commandRunning, setCommandRunning] = useState(false);
  const [commandErr, setCommandErr] = useState<string | null>(null);
  const [voiceStatus, setVoiceStatus] = useState<{
    intent: string;
    parser: string;
    summary: string;
    understood: boolean;
  } | null>(null);
  const [speakEnabled, setSpeakEnabled] = useState(true);
  const [listening, setListening] = useState(false);
  const recognitionRef = useRef<SpeechRecognitionLike | null>(null);

  function speakText(text: string) {
    if (!speakEnabled || typeof window === 'undefined' || !('speechSynthesis' in window)) return;
    window.speechSynthesis.cancel();
    const utter = new SpeechSynthesisUtterance(text);
    utter.rate = 1.02;
    window.speechSynthesis.speak(utter);
  }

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
      const data = json as VerifyResponse;
      setVerifyRes(data);
      speakText(data.voice_summary);
    } catch (e) {
      setVerifyErr(e instanceof Error ? e.message : 'Error');
      setVerifyRes(null);
    }
  }

  async function runCommand(rawText: string) {
    const text = rawText.trim();
    if (!text) return;

    setCommandRunning(true);
    setCommandErr(null);
    setVerifyErr(null);
    setSweepErr(null);
    setDiscoverErr(null);

    try {
      const res = await fetch('/api/v1/assistant/command', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          command: text,
          expression: expr,
          variable: pane2Tab === 'family' ? (familyVar.trim() || 'x') : 'x',
          params: { a: paramA, b: paramB },
          k: paramK,
          domain,
          start: -5,
          end: 5,
          steps: 41,
        }),
      });
      const json = (await res.json()) as CommandResponse & { detail?: string };
      if (!res.ok) throw new Error(json.detail || 'Command failed');

      setVoiceStatus({
        intent: json.intent,
        parser: json.parser,
        summary: json.voice_summary,
        understood: json.understood,
      });

      const upd = json.updates;
      if (upd.domain) setDomain(upd.domain);
      if (upd.before !== undefined) setBefore(upd.before);
      if (upd.after !== undefined) setAfter(upd.after);
      if (upd.expression) setExpr(upd.expression);
      if (upd.params?.a !== undefined) setParamA(upd.params.a);
      if (upd.params?.b !== undefined) setParamB(upd.params.b);
      if (upd.k !== undefined) setParamK(upd.k);
      if (upd.pane2_tab) setPane2Tab(upd.pane2_tab);

      if (json.verify_result) setVerifyRes(json.verify_result);
      if (json.sweep_result) setSweepRes(json.sweep_result);

      if (json.discover_result) {
        const disc = json.discover_result;
        setDiscoverRes(disc);
        setPointsText(disc.input_points.map((p) => `${p.x}, ${p.y}`).join('\n'));
        if (upd.select_all) {
          const allIds = [
            ...disc.candidates.map((c) => c.id),
            ...(disc.generalized_family?.variants.map((v) => v.id) ?? []),
          ];
          setSelectedIds(allIds);
        } else {
          const exactIds = disc.candidates.filter((c) => c.exact).map((c) => c.id);
          setSelectedIds(exactIds.length > 0 ? exactIds : disc.candidates.slice(0, 2).map((c) => c.id));
        }
      } else if (upd.select_all && discoverRes) {
        const allIds = [
          ...discoverRes.candidates.map((c) => c.id),
          ...(discoverRes.generalized_family?.variants.map((v) => v.id) ?? []),
        ];
        setSelectedIds(allIds);
      }

      speakText(json.voice_summary);
    } catch (e) {
      setCommandErr(e instanceof Error ? e.message : 'Command error');
    } finally {
      setCommandRunning(false);
    }
  }

  // Keep latest runCommand accessible inside Web Speech callbacks
  const runCommandRef = useRef(runCommand);
  runCommandRef.current = runCommand;

  function handleCommandSubmit(e: FormEvent) {
    e.preventDefault();
    void runCommand(commandText);
  }

  function toggleMic() {
    if (listening && recognitionRef.current) {
      recognitionRef.current.stop();
      setListening(false);
      return;
    }

    const Ctor = getSpeechCtor();
    if (!Ctor) {
      setCommandErr('Voice input is not supported in this browser. Open http://localhost:5173 in Chrome or type a command.');
      return;
    }

    setCommandErr(null);
    const rec = new Ctor();
    rec.lang = 'en-US';
    rec.interimResults = false;
    rec.maxAlternatives = 1;

    rec.onresult = (ev) => {
      const transcript = ev.results[0][0].transcript;
      setCommandText(transcript);
      void runCommandRef.current(transcript);
    };
    rec.onerror = (ev) => {
      if (ev.error === 'not-allowed') {
        setCommandErr('Microphone access denied. Allow mic permission in Chrome or type your command.');
      } else if (ev.error !== 'aborted') {
        setCommandErr(`Voice error: ${ev.error}`);
      }
      setListening(false);
    };
    rec.onend = () => {
      setListening(false);
    };

    recognitionRef.current = rec;
    setListening(true);
    rec.start();
  }

  useEffect(() => {
    return () => {
      recognitionRef.current?.stop();
      if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
        window.speechSynthesis.cancel();
      }
    };
  }, []);

  useEffect(() => {
    let cancelled = false;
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
        if (!cancelled) setSweepRes(json);
      } catch (e) {
        if (!cancelled) setSweepErr(e instanceof Error ? e.message : 'Error');
      }
    }, 120);
    return () => {
      cancelled = true;
      clearTimeout(t);
    };
  }, [expr, paramA, paramB, domain]);

  async function runDiscover(
    rawPoints?: { x: number; y: number; status: 'ok' }[],
    varName?: string
  ) {
    setDiscoverErr(null);
    setOverlayErr(null);
    try {
      const pts = rawPoints ?? parsePointsText(pointsText);
      const targetVar = varName ?? (familyVar.trim() || 'x');
      const res = await fetch('/api/v1/patterns/discover', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ points: pts, variable: targetVar }),
      });
      const json = (await res.json()) as DiscoverResponse & { detail?: string };
      if (!res.ok) throw new Error(json.detail || 'Discovery failed');
      setDiscoverRes(json);

      const exactIds = json.candidates.filter((c) => c.exact).map((c) => c.id);
      setSelectedIds(exactIds.length > 0 ? exactIds : json.candidates.slice(0, 2).map((c) => c.id));
    } catch (e) {
      setDiscoverErr(e instanceof Error ? e.message : 'Error');
      setDiscoverRes(null);
      setSelectedIds([]);
      setOverlayCurves([]);
    }
  }

  function sendSweepToFamily() {
    if (!sweepRes) return;
    const valid = sweepRes.points.filter((p) => p.status === 'ok' && p.y !== null);
    if (valid.length < 3) {
      setSweepErr('Need at least 3 valid sweep points to discover a family.');
      return;
    }
    const maxSample = 6;
    const sampled: { x: number; y: number; status: 'ok' }[] = [];
    if (valid.length <= maxSample) {
      for (const p of valid) sampled.push({ x: p.x, y: p.y as number, status: 'ok' });
    } else {
      for (let i = 0; i < maxSample; i++) {
        const idx = Math.round((i * (valid.length - 1)) / (maxSample - 1));
        const p = valid[idx];
        sampled.push({ x: p.x, y: p.y as number, status: 'ok' });
      }
    }
    setPointsText(sampled.map((p) => `${p.x}, ${p.y}`).join('\n'));
    setFamilyVar(sweepRes.variable);
    setPane2Tab('family');
    void runDiscover(sampled, sweepRes.variable);
  }

  const allSelectableItems = useMemo(() => {
    if (!discoverRes) return [];
    const items: {
      id: string;
      label: string;
      formula: string;
      isVariant: boolean;
      paramName?: string;
    }[] = [];

    for (const c of discoverRes.candidates) {
      items.push({
        id: c.id,
        label: `${c.family}: ${c.formula}`,
        formula: c.formula,
        isVariant: false,
      });
    }
    if (discoverRes.generalized_family) {
      for (const v of discoverRes.generalized_family.variants) {
        items.push({
          id: v.id,
          label: `${v.label} (${v.param}=${paramK})`,
          formula: v.formula,
          isVariant: true,
          paramName: v.param,
        });
      }
    }
    return items;
  }, [discoverRes, paramK]);

  function toggleCurve(id: string) {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
    );
  }

  useEffect(() => {
    if (pane2Tab !== 'family' || !discoverRes || selectedIds.length === 0) {
      setOverlayCurves([]);
      return;
    }

    const xs = discoverRes.input_points.map((p) => p.x);
    if (xs.length === 0) return;
    if (discoverRes.separating_point) xs.push(discoverRes.separating_point.x);

    const xMin = Math.min(...xs);
    const xMax = Math.max(...xs);
    const pad = Math.max(1, (xMax - xMin) * 0.2);
    const start = xMin - pad;
    const end = xMax + pad;

    const chosen = allSelectableItems.filter((item) => selectedIds.includes(item.id));
    let cancelled = false;

    const timer = setTimeout(async () => {
      setOverlayErr(null);
      try {
        const results = await Promise.all(
          chosen.map(async (item, idx): Promise<OverlayCurve> => {
            const params =
              item.isVariant && item.paramName ? { [item.paramName]: paramK } : {};
            const res = await fetch('/api/v1/examples/sweep', {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                expression: item.formula,
                variable: familyVar.trim() || 'x',
                start,
                end,
                steps: 81,
                params,
                domain: 'real',
              }),
            });
            const json = (await res.json()) as SweepResponse & { detail?: string };
            if (!res.ok) throw new Error(json.detail || `Failed to plot ${item.label}`);
            return {
              id: item.id,
              label: item.label,
              points: json.points,
              color: PALETTE[idx % PALETTE.length],
              dash: item.isVariant ? 'dash' : 'solid',
            };
          })
        );
        if (!cancelled) setOverlayCurves(results);
      } catch (e) {
        if (!cancelled) setOverlayErr(e instanceof Error ? e.message : 'Plot error');
      }
    }, 100);

    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [pane2Tab, discoverRes, selectedIds, paramK, familyVar, allSelectableItems]);

  const selectedHazards = useMemo(() => {
    if (!discoverRes) return [];
    return discoverRes.candidates
      .filter((c) => selectedIds.includes(c.id))
      .flatMap((c) => c.hazards.map((h) => `${c.family}: ${h.message}`));
  }, [discoverRes, selectedIds]);

  return (
    <div className="shell">
      <header className="topbar">
        <strong>Axiom Studio · Stage 4</strong>
        <div className="topbar-right">
          <button
            className={`chip-btn ${speakEnabled ? 'tts-on' : ''}`}
            onClick={() => {
              const next = !speakEnabled;
              setSpeakEnabled(next);
              if (!next && typeof window !== 'undefined' && 'speechSynthesis' in window) {
                window.speechSynthesis.cancel();
              }
            }}
          >
            {speakEnabled ? 'Voice: ON' : 'Voice: OFF'}
          </button>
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
        </div>
      </header>

      <section className="command-bar">
        <form className="command-form" onSubmit={handleCommandSubmit}>
          <input
            value={commandText}
            onChange={(e) => setCommandText(e.target.value)}
            placeholder='Try: "what if a becomes negative 2 and b is 3" or "check if x^2 = 4 gives x = 2"'
          />
          <button
            type="button"
            className={`btn mic-btn ${listening ? 'listening' : ''}`}
            onClick={toggleMic}
          >
            {listening ? 'Stop Mic' : 'Mic'}
          </button>
          <button type="submit" className="btn" disabled={commandRunning}>
            {commandRunning ? 'Running...' : 'Run'}
          </button>
        </form>

        <div className="preset-row">
          {QUICK_COMMANDS.map((sample) => (
            <button
              key={sample}
              type="button"
              className="chip-btn"
              onClick={() => {
                setCommandText(sample);
                void runCommand(sample);
              }}
            >
              {sample}
            </button>
          ))}
        </div>

        {commandErr && <div className="err">{commandErr}</div>}

        {voiceStatus && (
          <div className={`voice-bar ${voiceStatus.understood ? 'ok' : 'miss'}`}>
            <span className="pill-meta">
              {voiceStatus.intent} · {voiceStatus.parser}
            </span>
            <span>{voiceStatus.summary}</span>
            {speakEnabled && (
              <button
                type="button"
                className="chip-btn"
                onClick={() => speakText(voiceStatus.summary)}
              >
                Replay
              </button>
            )}
          </div>
        )}
      </section>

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
          <button className="btn" onClick={() => void runVerify()}>
            Audit Step
          </button>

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
                <div key={i} className="warn">Warning: {h.message}</div>
              ))}
            </div>
          )}
        </section>

        {/* Pane 2: Example Runner + Curve Family Explorer */}
        <section className="pane">
          <div className="pane-header">
            <h3>2. Explorer</h3>
            <div className="tabs">
              <button
                className={pane2Tab === 'sweep' ? 'active' : ''}
                onClick={() => setPane2Tab('sweep')}
              >
                Sweep
              </button>
              <button
                className={pane2Tab === 'family' ? 'active' : ''}
                onClick={() => setPane2Tab('family')}
              >
                Curve Family
              </button>
            </div>
          </div>

          {pane2Tab === 'sweep' && (
            <>
              <label>
                Expression (uses x, a, b)
                <input value={expr} onChange={(e) => setExpr(e.target.value)} />
              </label>
              <label>
                a = {paramA}
                <input
                  type="range"
                  min={-5}
                  max={5}
                  step={0.5}
                  value={paramA}
                  onChange={(e) => setParamA(Number(e.target.value))}
                />
              </label>
              <label>
                b = {paramB}
                <input
                  type="range"
                  min={-4}
                  max={4}
                  step={0.5}
                  value={paramB}
                  onChange={(e) => setParamB(Number(e.target.value))}
                />
              </label>

              <button className="btn secondary" onClick={sendSweepToFamily}>
                Send 6 points to Curve Family
              </button>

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
            </>
          )}

          {pane2Tab === 'family' && (
            <>
              <div className="preset-row">
                {Object.entries(PRESETS).map(([key, preset]) => (
                  <button
                    key={key}
                    className="chip-btn"
                    onClick={() => {
                      setPointsText(preset.text);
                      setFamilyVar(preset.variable);
                      void runDiscover(parsePointsText(preset.text), preset.variable);
                    }}
                  >
                    {preset.label}
                  </button>
                ))}
              </div>

              <div className="points-controls">
                <label className="grow">
                  Points (one "x, y" per line)
                  <textarea
                    rows={4}
                    value={pointsText}
                    onChange={(e) => setPointsText(e.target.value)}
                  />
                </label>
                <label className="var-input">
                  Var
                  <input value={familyVar} onChange={(e) => setFamilyVar(e.target.value)} />
                </label>
              </div>

              <button className="btn" onClick={() => void runDiscover()}>
                Discover Curve Family
              </button>

              {discoverErr && <div className="err">{discoverErr}</div>}
              {overlayErr && <div className="err">{overlayErr}</div>}

              {discoverRes && (
                <div className="family-panel">
                  <p className="summary">{discoverRes.voice_summary}</p>
                  {discoverRes.sequence_hint && (
                    <div className="hint">{discoverRes.sequence_hint}</div>
                  )}

                  <div className="select-bar">
                    <strong>Competing Equations ({discoverRes.candidates.length})</strong>
                    <div className="select-actions">
                      <button
                        className="chip-btn"
                        onClick={() => setSelectedIds(allSelectableItems.map((i) => i.id))}
                      >
                        Select All
                      </button>
                      <button className="chip-btn" onClick={() => setSelectedIds([])}>
                        Clear
                      </button>
                    </div>
                  </div>

                  <div className="curve-list">
                    {discoverRes.candidates.map((c) => (
                      <label key={c.id} className="curve-item">
                        <input
                          type="checkbox"
                          checked={selectedIds.includes(c.id)}
                          onChange={() => toggleCurve(c.id)}
                        />
                        <span>
                          <strong>{c.family}</strong>{' '}
                          <span className={c.exact ? 'pill-ok' : 'pill-warn'}>
                            {c.exact ? 'exact' : `err ${c.max_error}`}
                          </span>
                          <br />
                          <code>{c.formula}</code>
                        </span>
                      </label>
                    ))}
                  </div>

                  {discoverRes.generalized_family && (
                    <div className="gen-box">
                      <strong>Generalized Family (Infinite Curves)</strong>
                      <code className="gen-formula">
                        {discoverRes.generalized_family.general_formula}
                      </code>
                      <label>
                        {discoverRes.generalized_family.param} = {paramK}
                        <input
                          type="range"
                          min={-0.5}
                          max={0.5}
                          step={0.01}
                          value={paramK}
                          onChange={(e) => setParamK(Number(e.target.value))}
                        />
                      </label>
                      {discoverRes.generalized_family.variants.map((v) => (
                        <label key={v.id} className="curve-item">
                          <input
                            type="checkbox"
                            checked={selectedIds.includes(v.id)}
                            onChange={() => toggleCurve(v.id)}
                          />
                          <span>{v.label}</span>
                        </label>
                      ))}
                    </div>
                  )}

                  {discoverRes.separating_point && (
                    <div className="sep-box">
                      <strong>
                        Best Separating Point: {familyVar} = {discoverRes.separating_point.x}
                      </strong>{' '}
                      ({discoverRes.separating_point.region}, spread{' '}
                      {discoverRes.separating_point.spread})
                      <ul>
                        {discoverRes.separating_point.predictions.map((p) => (
                          <li key={p.id}>
                            {p.family}: <code>{p.y}</code>
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}
                </div>
              )}
            </>
          )}
        </section>

        {/* Pane 3: Live Graph */}
        <section className="pane">
          <h3>
            {pane2Tab === 'sweep'
              ? '3. Live Variation Graph'
              : `3. Curve Family Overlay (${overlayCurves.length} plotted)`}
          </h3>
          <LiveGraph
            mode={pane2Tab}
            sweepData={sweepRes}
            overlayCurves={overlayCurves}
            pinchPoints={pane2Tab === 'family' ? (discoverRes?.input_points ?? []) : []}
            separatingPoint={pane2Tab === 'family' ? (discoverRes?.separating_point ?? null) : null}
            variable={pane2Tab === 'family' ? familyVar : (sweepRes?.variable ?? 'x')}
          />

          {pane2Tab === 'sweep' &&
            sweepRes?.hazards.map((h, i) => (
              <div key={i} className="warn">Warning: {h.message}</div>
            ))}

          {pane2Tab === 'family' &&
            selectedHazards.map((msg, i) => (
              <div key={i} className="warn">Warning: {msg}</div>
            ))}
        </section>
      </main>
    </div>
  );
}
