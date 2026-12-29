import { useState } from "react";
import TopNav from "./components/TopNav.jsx";
import SessionStatus from "./components/SessionStatus.jsx";
import DemoReplayBar from "./components/DemoReplayBar.jsx";
import LiveCallView from "./views/LiveCallView.jsx";
import TranscriptView from "./views/TranscriptView.jsx";
import SecurityAlertView from "./views/SecurityAlertView.jsx";
import EvaluationView from "./views/EvaluationView.jsx";

const VIEWS = [
  { id: "live", label: "Live Call", icon: "🎙️", view: LiveCallView },
  { id: "transcript", label: "Transcript", icon: "📜", view: TranscriptView },
  { id: "alert", label: "Alert & Evidence", icon: "🛡️", view: SecurityAlertView },
  { id: "evaluation", label: "Evaluation", icon: "📊", view: EvaluationView },
];

export default function App() {
  const [active, setActive] = useState("live");
  const ActiveView = VIEWS.find((v) => v.id === active)?.view || LiveCallView;

  return (
    <div className="vg-grid-bg flex min-h-screen flex-col">
      <TopNav
        views={VIEWS}
        active={active}
        onChange={setActive}
      />

      <div className="mx-auto w-full max-w-7xl flex-1 px-4 py-4">
        {/* Persistent session status + SIH demo replay bar */}
        <div className="mb-4 space-y-3">
          <SessionStatus />
          <DemoReplayBar />
        </div>

        <main className="vg-panel overflow-hidden">
          <ActiveView />
        </main>
      </div>

      <footer className="border-t border-vg-line px-6 py-2 text-center text-xs text-vg-muted">
        VoiceGuard · real-time voice-spoof &amp; fraud detection · advisory only —
        never auto-terminates calls
      </footer>
    </div>
  );
}
