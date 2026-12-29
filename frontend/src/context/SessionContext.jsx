import {
  createContext,
  useContext,
  useEffect,
  useRef,
  useState,
  useCallback,
} from "react";
import {
  createSession,
  verifyIdentity as apiVerifyIdentity,
  replayDemo as apiReplayDemo,
  AudioSocketManager,
  SignalingSocketManager,
} from "../api/voiceguardClient.js";
import { PcmStreamer } from "../audio/pcmStreamer.js";

const SessionContext = createContext(null);

export function SessionProvider({ children }) {
  // ---- session + latest evidence state --------------------------------
  const [session, setSession] = useState(null); // { sessionId, callStartTs, identityStatus, identityMethod }
  const [identity, setIdentity] = useState({ status: "UNVERIFIED", method: "" });
  const [audio, setAudio] = useState(null); // latest audio_update payload
  const [decision, setDecision] = useState(null); // latest decision_update
  const [transcript, setTranscript] = useState([]); // [{ text, spans, ts }]
  const [spans, setSpans] = useState([]); // rolling critical spans
  const [latency, setLatency] = useState({}); // latest latency_metrics
  const [recentEvents, setRecentEvents] = useState([]); // recent event types
  const [callActive, setCallActive] = useState(false);
  const [audioWsOpen, setAudioWsOpen] = useState(false);
  const [signalWsOpen, setSignalWsOpen] = useState(false);
  const [streaming, setStreaming] = useState(false);
  const [role, setRoleState] = useState("Caller");
  const [error, setError] = useState(null);
  const [demoRunning, setDemoRunning] = useState(false);
  const [demoResult, setDemoResult] = useState(null);

  // ---- refs ----------------------------------------------------------
  const audioMgrRef = useRef(null);
  const signalMgrRef = useRef(null);
  const streamerRef = useRef(null);
  const sessionRef = useRef(null);
  const roleRef = useRef(role);
  roleRef.current = role;

  const pushEvent = useCallback((type) => {
    setRecentEvents((prev) => {
      const next = [...prev, type];
      return next.slice(-40);
    });
  }, []);

  // ---- audio WS event dispatch ----------------------------------------
  const handleAudioMessage = useCallback((evt) => {
    switch (evt.type) {
      case "audio_update":
        setAudio(evt);
        pushEvent("audio_update");
        break;
      case "transcript_update": {
        const entry = {
          text: evt.text || "",
          spans: evt.spans || [],
          ts: Date.now(),
        };
        setTranscript((prev) => [...prev.slice(-49), entry]);
        if (evt.spans && evt.spans.length) {
          setSpans((prev) => {
            const seen = new Set(prev.map((s) => `${s.span_type}:${s.text}`));
            const fresh = evt.spans.filter(
              (s) => !seen.has(`${s.span_type}:${s.text}`)
            );
            return [...prev, ...fresh].slice(-200);
          });
        }
        pushEvent("transcript_update");
        break;
      }
      case "decision_update":
        setDecision(evt);
        pushEvent("decision_update");
        break;
      case "latency_metrics":
        setLatency(evt);
        pushEvent("latency_metrics");
        break;
      case "identity_update":
        setIdentity({ status: evt.status, method: evt.method || "" });
        pushEvent("identity_update");
        break;
      default:
        pushEvent(evt.type || "unknown");
    }
  }, [pushEvent]);

  // ---- session lifecycle ---------------------------------------------
  const startSession = useCallback(async () => {
    setError(null);
    setDemoResult(null);
    try {
      const res = await createSession({});
      const sid = res.session_id;
      sessionRef.current = sid;
      setSession({
        sessionId: sid,
        callStartTs: res.call_start_ts,
        identityStatus: res.identity_status || "UNVERIFIED",
        identityMethod: "",
      });
      setIdentity({ status: res.identity_status || "UNVERIFIED", method: "" });
      setTranscript([]);
      setSpans([]);
      setAudio(null);
      setDecision(null);
      setLatency({});
      setRecentEvents([]);
      // open the live-audio WebSocket for this session
      const mgr = new AudioSocketManager(sid, {
        onMessage: handleAudioMessage,
        onOpen: () => setAudioWsOpen(true),
        onClose: () => {
          setAudioWsOpen(false);
          setStreaming(false);
          if (streamerRef.current) streamerRef.current.stop();
        },
        onError: (e) => setError(String(e?.message || e)),
      });
      audioMgrRef.current = mgr;
      mgr.connect();
      setCallActive(true);
      return sid;
    } catch (e) {
      setError(String(e?.message || e));
      throw e;
    }
  }, [handleAudioMessage]);

  const endSession = useCallback(() => {
    if (streamerRef.current) streamerRef.current.stop();
    if (audioMgrRef.current) audioMgrRef.current.close();
    if (signalMgrRef.current) signalMgrRef.current.close();
    audioMgrRef.current = null;
    signalMgrRef.current = null;
    setAudioWsOpen(false);
    setSignalWsOpen(false);
    setStreaming(false);
    setCallActive(false);
    setSession(null);
    sessionRef.current = null;
  }, []);

  // ---- identity ------------------------------------------------------
  const verifyIdentity = useCallback(
    async (status, method) => {
      const sid = sessionRef.current || session?.sessionId;
      if (!sid) return;
      try {
        const res = await apiVerifyIdentity(sid, status, method);
        setIdentity({ status: res.identity_status, method: res.identity_method });
        if (res.decision) setDecision(res.decision);
        pushEvent("identity_update");
        return res;
      } catch (e) {
        setError(String(e?.message || e));
        throw e;
      }
    },
    [session, pushEvent]
  );

  // ---- demo replay --------------------------------------------------
  const replayDemo = useCallback(async (demoId) => {
    const sid = sessionRef.current || session?.sessionId;
    if (!sid) return;
    setDemoRunning(true);
    setError(null);
    try {
      const res = await apiReplayDemo(sid, demoId);
      // The replay runs through the same pipeline; surface its decision.
      if (res.decision) setDecision(res.decision);
      setDemoResult(res);
      // Also fold the replay's transcript/spans into the rolling view.
      if (res.events) {
        const newTranscript = [];
        const newSpans = [];
        for (const ev of res.events) {
          if (ev.type === "transcript_update") {
            newTranscript.push({
              text: ev.text || "",
              spans: ev.spans || [],
              ts: Date.now(),
            });
            if (ev.spans) newSpans.push(...ev.spans);
          }
        }
        if (newTranscript.length) {
          setTranscript((prev) => [...prev.slice(-49), ...newTranscript]);
        }
        if (newSpans.length) {
          setSpans((prev) => {
            const seen = new Set(prev.map((s) => `${s.span_type}:${s.text}`));
            const fresh = newSpans.filter(
              (s) => !seen.has(`${s.span_type}:${s.text}`)
            );
            return [...prev, ...fresh].slice(-200);
          });
        }
      }
      return res;
    } catch (e) {
      setError(String(e?.message || e));
      throw e;
    } finally {
      setDemoRunning(false);
    }
  }, [session]);

  // ---- role + signaling ---------------------------------------------
  const setRole = useCallback((nextRole) => {
    setRoleState(nextRole);
    // (Re)connect signaling WS with the new role when a session is active.
    const sid = sessionRef.current;
    if (!sid) return;
    if (signalMgrRef.current) signalMgrRef.current.close();
    const mgr = new SignalingSocketManager(sid, nextRole, {
      onOpen: () => setSignalWsOpen(true),
      onClose: () => setSignalWsOpen(false),
      onError: (e) => setError(String(e?.message || e)),
    });
    signalMgrRef.current = mgr;
    mgr.connect();
  }, []);

  const sendSignaling = useCallback((message) => {
    if (signalMgrRef.current) return signalMgrRef.current.send(message);
    return false;
  }, []);

  // ---- caller audio streamer -----------------------------------------
  const startCallerAudio = useCallback(() => {
    // Ensure the audio WebSocket is open before streaming.
    if (
      !audioMgrRef.current ||
      audioMgrRef.current.readyState !== WebSocket.OPEN
    ) {
      if (audioMgrRef.current) audioMgrRef.current.connect();
    }
    if (streamerRef.current && streamerRef.current.isActive) return;
    const streamer = new PcmStreamer({
      onPcm: (pcm) => {
        if (audioMgrRef.current) audioMgrRef.current.sendPcm(pcm);
      },
      onError: (e) =>
        setError(`Microphone access failed: ${String(e?.message || e)}`),
      onState: (st) => setStreaming(st === "streaming"),
    });
    streamerRef.current = streamer;
    streamer.start();
  }, []);

  const stopCallerAudio = useCallback(() => {
    if (streamerRef.current) streamerRef.current.stop();
  }, []);

  // cleanup on unmount
  useEffect(() => {
    return () => {
      if (streamerRef.current) streamerRef.current.stop();
      if (audioMgrRef.current) audioMgrRef.current.close();
      if (signalMgrRef.current) signalMgrRef.current.close();
    };
  }, []);

  const value = {
    session,
    identity,
    audio,
    decision,
    transcript,
    spans,
    latency,
    recentEvents,
    callActive,
    audioWsOpen,
    signalWsOpen,
    streaming,
    role,
    error,
    demoRunning,
    demoResult,
    startSession,
    endSession,
    verifyIdentity,
    replayDemo,
    setRole,
    sendSignaling,
    startCallerAudio,
    stopCallerAudio,
    clearError: () => setError(null),
  };

  return <SessionContext.Provider value={value}>{children}</SessionContext.Provider>;
}

export function useSession() {
  const ctx = useContext(SessionContext);
  if (!ctx) throw new Error("useSession must be used within a SessionProvider");
  return ctx;
}
