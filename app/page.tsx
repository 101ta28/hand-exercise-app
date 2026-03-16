"use client";

import { useEffect, useMemo, useRef, useState } from "react";

type HandShape = "rock" | "paper" | "point";
type HandSide = "left" | "right";
type SessionState = "idle" | "playing" | "success" | "failed" | "complete";
type TrackingState = "loading" | "ready" | "running" | "error";

type PoseTarget = {
  left: HandShape;
  right: HandShape;
  instruction: string;
};

type Level = {
  id: number;
  name: string;
  timeLimit: number;
  steps: PoseTarget[];
};

type Landmark = {
  x: number;
  y: number;
  z: number;
};

type HandednessCategory = {
  categoryName: string;
  score: number;
};

type HandLandmarkerResult = {
  landmarks?: Landmark[][];
  handednesses?: HandednessCategory[][];
};

type HandLandmarkerInstance = {
  detectForVideo: (
    video: HTMLVideoElement,
    timestampMs: number,
  ) => HandLandmarkerResult;
  setOptions: (options: { runningMode: "IMAGE" | "VIDEO" }) => Promise<void>;
  close?: () => void;
};

type VisionModule = {
  FilesetResolver: {
    forVisionTasks: (wasmRoot: string) => Promise<unknown>;
  };
  HandLandmarker: {
    createFromOptions: (
      vision: unknown,
      options: {
        baseOptions: {
          modelAssetPath: string;
          delegate: "GPU";
        };
        runningMode: "IMAGE" | "VIDEO";
        numHands: number;
        minHandDetectionConfidence: number;
        minHandPresenceConfidence: number;
        minTrackingConfidence: number;
      },
    ) => Promise<HandLandmarkerInstance>;
  };
};

const handLabels: Record<HandShape, string> = {
  rock: "グー",
  paper: "パー",
  point: "人差し指",
};

const levels: Level[] = [
  {
    id: 1,
    name: "ウォームアップ",
    timeLimit: 8,
    steps: [
      {
        left: "rock",
        right: "point",
        instruction: "左手をグー、右手を人差し指だけにしましょう",
      },
      {
        left: "paper",
        right: "rock",
        instruction: "次は左手をパー、右手をグーに変えましょう",
      },
    ],
  },
  {
    id: 2,
    name: "切り替えチャレンジ",
    timeLimit: 7,
    steps: [
      {
        left: "point",
        right: "paper",
        instruction: "左手は人差し指、右手はパーです",
      },
      {
        left: "rock",
        right: "paper",
        instruction: "左手だけグーに変えてみましょう",
      },
      {
        left: "paper",
        right: "point",
        instruction: "最後に左手をパー、右手を人差し指にします",
      },
    ],
  },
  {
    id: 3,
    name: "集中トレーニング",
    timeLimit: 6,
    steps: [
      {
        left: "paper",
        right: "paper",
        instruction: "両手をパーにそろえましょう",
      },
      {
        left: "rock",
        right: "point",
        instruction: "左をグー、右を人差し指にします",
      },
      {
        left: "point",
        right: "rock",
        instruction: "左を人差し指、右をグーに切り替えます",
      },
      {
        left: "paper",
        right: "paper",
        instruction: "最後に両手をパーにそろえましょう",
      },
    ],
  },
  {
    id: 4,
    name: "ダブルタスク",
    timeLimit: 6,
    steps: [
      {
        left: "point",
        right: "paper",
        instruction: "左手は人差し指、右手はパーです",
      },
      {
        left: "rock",
        right: "point",
        instruction: "次は左をグー、右を人差し指に変えます",
      },
      {
        left: "paper",
        right: "rock",
        instruction: "左をパー、右をグーにします",
      },
      {
        left: "point",
        right: "rock",
        instruction: "最後は左を人差し指、右をグーにします",
      },
    ],
  },
];

const initialDetectedPose: Record<HandSide, HandShape> = {
  left: "rock",
  right: "rock",
};

const MEDIAPIPE_IMPORT_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0";
const MEDIAPIPE_WASM_URL =
  "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.0/wasm";
const MEDIAPIPE_MODEL_URL =
  "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task";

export default function Home() {
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const handLandmarkerRef = useRef<HandLandmarkerInstance | null>(null);
  const animationFrameRef = useRef<number | null>(null);
  const lastVideoTimeRef = useRef(-1);

  const [cameraReady, setCameraReady] = useState(false);
  const [cameraError, setCameraError] = useState("");
  const [detectedPose, setDetectedPose] =
    useState<Record<HandSide, HandShape>>(initialDetectedPose);
  const [levelIndex, setLevelIndex] = useState(0);
  const [stepIndex, setStepIndex] = useState(0);
  const [timeLeft, setTimeLeft] = useState(levels[0].timeLimit);
  const [sessionState, setSessionState] = useState<SessionState>("idle");
  const [trackingState, setTrackingState] = useState<TrackingState>("loading");
  const [trackingMessage, setTrackingMessage] = useState(
    "MediaPipe Hand Landmarker を読み込んでいます。",
  );

  const currentLevel = levels[levelIndex];
  const currentStep = currentLevel.steps[stepIndex];

  const progressText = useMemo(() => {
    return `レベル ${currentLevel.id} / ${levels.length} ・ 手順 ${
      stepIndex + 1
    } / ${currentLevel.steps.length}`;
  }, [currentLevel, stepIndex]);

  useEffect(() => {
    let mounted = true;

    async function setupCameraAndTracking() {
      if (!navigator.mediaDevices?.getUserMedia) {
        if (mounted) {
          setCameraError("この端末では Web カメラを利用できません。");
          setTrackingState("error");
          setTrackingMessage("MediaPipe を開始できません。");
        }
        return;
      }

      try {
        const stream = await navigator.mediaDevices.getUserMedia({
          video: { facingMode: "user" },
          audio: false,
        });

        if (!mounted) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }

        streamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
        }
        setCameraReady(true);
        setTrackingMessage("MediaPipe を初期化しています。");

        const vision = (await import(
          /* webpackIgnore: true */ MEDIAPIPE_IMPORT_URL
        )) as VisionModule;

        const wasmFileset = await vision.FilesetResolver.forVisionTasks(
          MEDIAPIPE_WASM_URL,
        );

        if (!mounted) {
          return;
        }

        handLandmarkerRef.current =
          await vision.HandLandmarker.createFromOptions(wasmFileset, {
            baseOptions: {
              modelAssetPath: MEDIAPIPE_MODEL_URL,
              delegate: "GPU",
            },
            runningMode: "VIDEO",
            numHands: 2,
            minHandDetectionConfidence: 0.6,
            minHandPresenceConfidence: 0.6,
            minTrackingConfidence: 0.5,
          });

        if (!mounted) {
          return;
        }

        setTrackingState("ready");
        setTrackingMessage("MediaPipe の準備ができました。手をカメラに向けてください。");
      } catch {
        if (mounted) {
          setCameraError(
            "カメラまたは MediaPipe の開始に失敗しました。権限と通信状態を確認してください。",
          );
          setTrackingState("error");
          setTrackingMessage("MediaPipe を開始できませんでした。");
        }
      }
    }

    setupCameraAndTracking();

    return () => {
      mounted = false;
      if (animationFrameRef.current !== null) {
        window.cancelAnimationFrame(animationFrameRef.current);
      }
      streamRef.current?.getTracks().forEach((track) => track.stop());
      handLandmarkerRef.current?.close?.();
    };
  }, []);

  useEffect(() => {
    if (
      !cameraReady ||
      trackingState === "error" ||
      !videoRef.current ||
      !canvasRef.current ||
      !handLandmarkerRef.current
    ) {
      return;
    }

    const video = videoRef.current;
    const canvas = canvasRef.current;
    const context = canvas.getContext("2d");

    if (!context) {
      setTrackingState("error");
      setTrackingMessage("描画用キャンバスを利用できません。");
      return;
    }

    let cancelled = false;

    const renderLoop = async () => {
      if (cancelled) {
        return;
      }

      if (
        video.readyState >= HTMLMediaElement.HAVE_CURRENT_DATA &&
        video.videoWidth > 0 &&
        video.videoHeight > 0
      ) {
        if (trackingState !== "running") {
          setTrackingState("running");
          setTrackingMessage("MediaPipe で手の形を認識中です。");
        }

        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
        context.clearRect(0, 0, canvas.width, canvas.height);

        const now = performance.now();
        if (lastVideoTimeRef.current !== video.currentTime) {
          lastVideoTimeRef.current = video.currentTime;
          const result = handLandmarkerRef.current.detectForVideo(video, now);
          const pose = getPoseFromResult(result);
          if (pose) {
            setDetectedPose((current) => {
              if (
                current.left === pose.left &&
                current.right === pose.right
              ) {
                return current;
              }

              if (
                sessionState === "playing" &&
                pose.left === currentStep.left &&
                pose.right === currentStep.right
              ) {
                window.setTimeout(() => {
                  advanceSequence({
                    currentLevel,
                    levelIndex,
                    stepIndex,
                    setLevelIndex,
                    setStepIndex,
                    setTimeLeft,
                    setSessionState,
                  });
                }, 0);
              }

              return pose;
            });
          }

          drawHandOverlay(context, result, video.videoWidth, video.videoHeight);
        }
      }

      animationFrameRef.current = window.requestAnimationFrame(renderLoop);
    };

    animationFrameRef.current = window.requestAnimationFrame(renderLoop);

    return () => {
      cancelled = true;
      if (animationFrameRef.current !== null) {
        window.cancelAnimationFrame(animationFrameRef.current);
      }
    };
  }, [cameraReady, currentLevel, currentStep, levelIndex, sessionState, stepIndex, trackingState]);

  useEffect(() => {
    if (sessionState !== "playing") {
      return;
    }

    const timer = window.setInterval(() => {
      setTimeLeft((current) => {
        if (current <= 1) {
          window.clearInterval(timer);
          setSessionState("failed");
          return 0;
        }
        return current - 1;
      });
    }, 1000);

    return () => window.clearInterval(timer);
  }, [sessionState, levelIndex, stepIndex]);

  const startSession = () => {
    setLevelIndex(0);
    setStepIndex(0);
    setTimeLeft(levels[0].timeLimit);
    setDetectedPose(initialDetectedPose);
    setSessionState("playing");
  };

  const retryStep = () => {
    setTimeLeft(currentLevel.timeLimit);
    setSessionState("playing");
  };

  const updateHand = (side: HandSide, shape: HandShape) => {
    const nextPose = { ...detectedPose, [side]: shape };
    setDetectedPose(nextPose);

    if (
      sessionState === "playing" &&
      nextPose.left === currentStep.left &&
      nextPose.right === currentStep.right
    ) {
      advanceSequence({
        currentLevel,
        levelIndex,
        stepIndex,
        setLevelIndex,
        setStepIndex,
        setTimeLeft,
        setSessionState,
      });
    }
  };

  return (
    <main className="min-h-screen bg-[radial-gradient(circle_at_top,_#fff8dc,_#f7f2e4_42%,_#dceaf2_100%)] px-4 py-6 text-slate-900 sm:px-6 lg:px-8">
      <div className="mx-auto grid w-full max-w-7xl gap-6 lg:grid-cols-[1.2fr_0.8fr]">
        <section className="overflow-hidden rounded-[2rem] border border-white/70 bg-white/75 shadow-[0_24px_80px_rgba(63,82,96,0.18)] backdrop-blur">
          <div className="border-b border-slate-200/70 px-6 py-5 sm:px-8">
            <p className="text-sm font-semibold uppercase tracking-[0.3em] text-amber-600">
              Hand Exercise Studio
            </p>
            <h1 className="mt-2 text-3xl font-bold tracking-tight sm:text-5xl">
              手を動かして
              <br />
              楽しく脳トレ
            </h1>
            <p className="mt-4 max-w-2xl text-base leading-7 text-slate-600 sm:text-lg">
              MediaPipe で左右の手を認識し、表示された形どおりに動かして進めます。
              子供にも高齢者にも見やすい、大きな課題表示を優先しています。
            </p>
          </div>

          <div className="grid gap-6 px-6 py-6 sm:px-8 lg:grid-cols-[1.1fr_0.9fr]">
            <div className="space-y-4">
              <div className="relative overflow-hidden rounded-[1.5rem] bg-slate-950">
                <video
                  ref={videoRef}
                  autoPlay
                  muted
                  playsInline
                  className="aspect-[4/3] w-full scale-x-[-1] object-cover opacity-90"
                />
                <canvas
                  ref={canvasRef}
                  className="pointer-events-none absolute inset-0 h-full w-full scale-x-[-1]"
                />
                <div className="absolute inset-x-0 bottom-0 flex items-center justify-between bg-gradient-to-t from-slate-950 to-transparent px-4 py-4 text-white">
                  <div>
                    <p className="text-sm text-white/70">認識エンジン</p>
                    <p className="text-lg font-semibold">
                      {trackingState === "error" ? "MediaPipe エラー" : "MediaPipe"}
                    </p>
                  </div>
                  <div className="rounded-full bg-white/15 px-4 py-2 text-sm">
                    {trackingMessage}
                  </div>
                </div>
              </div>

              {cameraError ? (
                <p className="rounded-2xl bg-rose-50 px-4 py-3 text-sm font-medium text-rose-700">
                  {cameraError}
                </p>
              ) : null}

              <div className="grid gap-4 md:grid-cols-2">
                <StatusCard
                  title="左手の認識"
                  value={handLabels[detectedPose.left]}
                  accent="bg-amber-200"
                />
                <StatusCard
                  title="右手の認識"
                  value={handLabels[detectedPose.right]}
                  accent="bg-sky-200"
                />
              </div>
            </div>

            <div className="space-y-4">
              <div className="rounded-[1.5rem] bg-slate-900 p-5 text-white">
                <p className="text-sm uppercase tracking-[0.3em] text-amber-300">
                  現在の課題
                </p>
                <p className="mt-3 text-2xl font-bold">{currentLevel.name}</p>
                <p className="mt-2 text-sm text-white/70">{progressText}</p>

                <div className="mt-5 rounded-[1.25rem] bg-white/10 p-4">
                  <p className="text-sm text-white/70">やること</p>
                  <p className="mt-2 text-xl font-semibold leading-8">
                    {currentStep.instruction}
                  </p>
                </div>

                <div className="mt-5 grid grid-cols-2 gap-3">
                  <TargetChip side="左手" shape={currentStep.left} />
                  <TargetChip side="右手" shape={currentStep.right} />
                </div>

                <div className="mt-5">
                  <div className="flex items-center justify-between text-sm text-white/70">
                    <span>残り時間</span>
                    <span>{timeLeft} 秒</span>
                  </div>
                  <div className="mt-2 h-3 overflow-hidden rounded-full bg-white/10">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-amber-300 to-orange-400 transition-all"
                      style={{
                        width: `${(timeLeft / currentLevel.timeLimit) * 100}%`,
                      }}
                    />
                  </div>
                </div>

                <div className="mt-6 flex flex-wrap gap-3">
                  <button
                    type="button"
                    onClick={startSession}
                    className="rounded-full bg-amber-300 px-5 py-3 text-base font-bold text-slate-900 transition hover:bg-amber-200"
                  >
                    {sessionState === "idle" ? "はじめる" : "最初から"}
                  </button>
                  <button
                    type="button"
                    onClick={retryStep}
                    className="rounded-full border border-white/20 px-5 py-3 text-base font-semibold text-white transition hover:bg-white/10"
                  >
                    この手順をやり直す
                  </button>
                </div>
              </div>

              <div className="rounded-[1.5rem] border border-slate-200 bg-slate-50 p-5">
                <p className="text-sm font-semibold uppercase tracking-[0.3em] text-slate-500">
                  判定の状態
                </p>
                <SessionMessage state={sessionState} />
              </div>
            </div>
          </div>
        </section>

        <aside className="space-y-6">
          <section className="rounded-[2rem] border border-slate-200/80 bg-white/85 p-6 shadow-[0_20px_60px_rgba(48,65,85,0.14)]">
            <p className="text-sm font-semibold uppercase tracking-[0.3em] text-slate-500">
              認識コントロール
            </p>
            <h2 className="mt-2 text-2xl font-bold">MediaPipe と手動切り替え</h2>
            <p className="mt-3 text-sm leading-7 text-slate-600">
              通常は MediaPipe が自動で左右の手型を更新します。認識が難しい環境では、
              下のボタンで手動に近い確認もできます。
            </p>

            <div className="mt-6 grid gap-4">
              <TrackingStatusCard
                label="カメラ"
                value={cameraReady ? "準備完了" : "接続待ち"}
              />
              <TrackingStatusCard
                label="MediaPipe"
                value={trackingMessage}
              />
            </div>

            <div className="mt-6 space-y-5">
              <HandControls
                title="左手"
                selected={detectedPose.left}
                onSelect={(shape) => updateHand("left", shape)}
              />
              <HandControls
                title="右手"
                selected={detectedPose.right}
                onSelect={(shape) => updateHand("right", shape)}
              />
            </div>
          </section>

          <section className="rounded-[2rem] bg-slate-900 p-6 text-white shadow-[0_20px_60px_rgba(15,23,42,0.35)]">
            <p className="text-sm font-semibold uppercase tracking-[0.3em] text-sky-300">
              MediaPipe メモ
            </p>
            <ul className="mt-4 space-y-3 text-sm leading-7 text-white/80">
              <li>Hand Landmarker で 2 つの手を追跡し、左右別にグー・チョキ・パーへ変換しています。</li>
              <li>指先と関節の位置から簡易判定しているため、親指は補助的に扱っています。</li>
              <li>認識が不安定な場合は背景を単純にし、手を胸の前あたりに置くと安定しやすいです。</li>
            </ul>
          </section>
        </aside>
      </div>
    </main>
  );
}

function advanceSequence({
  currentLevel,
  levelIndex,
  stepIndex,
  setLevelIndex,
  setStepIndex,
  setTimeLeft,
  setSessionState,
}: {
  currentLevel: Level;
  levelIndex: number;
  stepIndex: number;
  setLevelIndex: React.Dispatch<React.SetStateAction<number>>;
  setStepIndex: React.Dispatch<React.SetStateAction<number>>;
  setTimeLeft: React.Dispatch<React.SetStateAction<number>>;
  setSessionState: React.Dispatch<React.SetStateAction<SessionState>>;
}) {
  if (stepIndex < currentLevel.steps.length - 1) {
    setStepIndex(stepIndex + 1);
    setTimeLeft(currentLevel.timeLimit);
    return;
  }

  if (levelIndex < levels.length - 1) {
    setSessionState("success");
    window.setTimeout(() => {
      const nextLevel = levels[levelIndex + 1];
      setLevelIndex(levelIndex + 1);
      setStepIndex(0);
      setTimeLeft(nextLevel.timeLimit);
      setSessionState("playing");
    }, 1200);
    return;
  }

  setSessionState("complete");
}

function getPoseFromResult(
  result: HandLandmarkerResult,
): Record<HandSide, HandShape> | null {
  const landmarks = result.landmarks ?? [];
  const handednesses = result.handednesses ?? [];

  if (landmarks.length === 0 || handednesses.length === 0) {
    return null;
  }

  const nextPose = { ...initialDetectedPose };

  landmarks.forEach((handLandmarks, index) => {
    const category = handednesses[index]?.[0]?.categoryName?.toLowerCase();
    const side =
      category === "left" ? "right" : category === "right" ? "left" : null;
    if (!side) {
      return;
    }
    nextPose[side] = classifyHandShape(handLandmarks, side);
  });

  return nextPose;
}

function classifyHandShape(landmarks: Landmark[], side: HandSide): HandShape {
  const fingerStates = {
    thumb: isThumbExtended(landmarks, side),
    index: isFingerExtended(landmarks, 8, 6, 5),
    middle: isFingerExtended(landmarks, 12, 10, 9),
    ring: isFingerExtended(landmarks, 16, 14, 13),
    pinky: isFingerExtended(landmarks, 20, 18, 17),
  };

  const extendedCount = Object.values(fingerStates).filter(Boolean).length;
  const foldedScore =
    Number(!fingerStates.middle) +
    Number(!fingerStates.ring) +
    Number(!fingerStates.pinky);

  if (extendedCount >= 4) {
    return "paper";
  }

  if (
    fingerStates.index &&
    foldedScore >= 2 &&
    isIndexClearlyDominant(landmarks)
  ) {
    return "point";
  }

  return "rock";
}

function isFingerExtended(
  landmarks: Landmark[],
  tipIndex: number,
  pipIndex: number,
  mcpIndex: number,
) {
  const tip = landmarks[tipIndex];
  const pip = landmarks[pipIndex];
  const mcp = landmarks[mcpIndex];

  const verticalExtended = tip.y < pip.y && pip.y < mcp.y;
  const distanceExtended =
    distanceBetween(tip, mcp) > distanceBetween(pip, mcp) * 1.15;

  return verticalExtended && distanceExtended;
}

function isThumbExtended(landmarks: Landmark[], side: HandSide) {
  const thumbTip = landmarks[4];
  const thumbIp = landmarks[3];

  if (side === "left") {
    return thumbTip.x < thumbIp.x;
  }

  return thumbTip.x > thumbIp.x;
}

function isIndexClearlyDominant(landmarks: Landmark[]) {
  const indexReach = distanceBetween(landmarks[8], landmarks[5]);
  const middleReach = distanceBetween(landmarks[12], landmarks[9]);
  const ringReach = distanceBetween(landmarks[16], landmarks[13]);

  return indexReach > middleReach * 1.2 && indexReach > ringReach * 1.35;
}

function distanceBetween(a: Landmark, b: Landmark) {
  return Math.hypot(a.x - b.x, a.y - b.y, a.z - b.z);
}

function drawHandOverlay(
  context: CanvasRenderingContext2D,
  result: HandLandmarkerResult,
  width: number,
  height: number,
) {
  const landmarks = result.landmarks ?? [];

  context.clearRect(0, 0, width, height);

  landmarks.forEach((handLandmarks) => {
    handLandmarks.forEach((landmark) => {
      context.beginPath();
      context.arc(landmark.x * width, landmark.y * height, 5, 0, Math.PI * 2);
      context.fillStyle = "#fbbf24";
      context.fill();
    });
  });
}

function StatusCard({
  title,
  value,
  accent,
}: {
  title: string;
  value: string;
  accent: string;
}) {
  return (
    <div className="rounded-[1.5rem] border border-slate-200 bg-white p-4">
      <div className={`mb-3 h-2 w-16 rounded-full ${accent}`} />
      <p className="text-sm text-slate-500">{title}</p>
      <p className="mt-1 text-3xl font-bold">{value}</p>
    </div>
  );
}

function TrackingStatusCard({
  label,
  value,
}: {
  label: string;
  value: string;
}) {
  return (
    <div className="rounded-[1.25rem] bg-slate-50 px-4 py-3 ring-1 ring-slate-200">
      <p className="text-sm text-slate-500">{label}</p>
      <p className="mt-1 text-base font-semibold text-slate-900">{value}</p>
    </div>
  );
}

function TargetChip({ side, shape }: { side: string; shape: HandShape }) {
  return (
    <div className="rounded-[1.25rem] border border-white/10 bg-white/10 px-4 py-3">
      <p className="text-sm text-white/70">{side}</p>
      <p className="mt-1 text-2xl font-bold">{handLabels[shape]}</p>
    </div>
  );
}

function SessionMessage({ state }: { state: SessionState }) {
  const textByState: Record<SessionState, string> = {
    idle: "「はじめる」を押すと最初の課題が始まります。",
    playing: "表示どおりの形がそろうと次へ進みます。",
    success: "レベルクリアです。次のレベルへ進みます。",
    failed: "時間切れです。「この手順をやり直す」で再挑戦できます。",
    complete: "すべてのレベルを達成しました。",
  };

  return <p className="mt-3 text-lg font-semibold text-slate-900">{textByState[state]}</p>;
}

function HandControls({
  title,
  selected,
  onSelect,
}: {
  title: string;
  selected: HandShape;
  onSelect: (shape: HandShape) => void;
}) {
  return (
    <div>
      <p className="mb-3 text-lg font-bold text-slate-900">{title}</p>
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        {(["rock", "paper", "point"] as HandShape[]).map((shape) => {
          const active = selected === shape;
          return (
            <button
              key={shape}
              type="button"
              onClick={() => onSelect(shape)}
              className={`rounded-[1.25rem] px-4 py-4 text-lg font-bold transition ${
                active
                  ? "bg-slate-900 text-white"
                  : "bg-white text-slate-700 ring-1 ring-slate-200 hover:bg-slate-100"
              }`}
            >
              {handLabels[shape]}
            </button>
          );
        })}
      </div>
    </div>
  );
}
