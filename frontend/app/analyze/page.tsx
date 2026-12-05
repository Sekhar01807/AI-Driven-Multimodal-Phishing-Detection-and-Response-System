"use client";

import React, { Suspense, useEffect, useRef, useState } from "react";
import { useRouter, useSearchParams } from "next/navigation";
import {
  FileCode2,
  FlaskConical,
  ImageIcon,
  Loader2,
  ScanSearch,
  Trash2,
  Upload,
} from "lucide-react";
import { apiClient, ApiError } from "@/lib/api";
import {
  AlertBanner,
  Badge,
  Button,
  Card,
  CardContent,
  CardHeader,
} from "@/components/ui/primitives";

const MAX_HTML_BYTES = 2 * 1024 * 1024;
const MAX_IMAGE_BYTES = 10 * 1024 * 1024;

const FALLBACK_PNG_BYTES = Uint8Array.from(
  atob(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
  ),
  (c) => c.charCodeAt(0)
);

async function buildFixtureScreenshot(
  variant: "phishing" | "legitimate"
): Promise<File> {
  if (typeof document !== "undefined") {
    const canvas = document.createElement("canvas");
    canvas.width = 480;
    canvas.height = 300;
    const ctx = canvas.getContext("2d");
    if (ctx) {
      ctx.fillStyle = variant === "phishing" ? "#fff1f2" : "#f8fafc";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.fillStyle = variant === "phishing" ? "#be123c" : "#0f766e";
      ctx.fillRect(0, 0, canvas.width, 46);
      ctx.fillStyle = "#ffffff";
      ctx.fillRect(60, 74, 360, 180);
      ctx.strokeStyle = "#cbd5e1";
      ctx.strokeRect(60, 74, 360, 180);
      ctx.fillStyle = "#0f172a";
      ctx.font = "bold 16px sans-serif";
      ctx.fillText(
        variant === "phishing"
          ? "Account Verification Required"
          : "Library Reference Documentation",
        84,
        112
      );
      ctx.fillStyle = "#e2e8f0";
      ctx.fillRect(84, 134, 312, 28);
      ctx.fillRect(84, 174, 312, 28);
      ctx.fillStyle = variant === "phishing" ? "#e11d48" : "#1d4ed8";
      ctx.fillRect(84, 214, 140, 26);

      const blob = await new Promise<Blob | null>((resolve) =>
        canvas.toBlob(resolve, "image/png")
      );
      if (blob) {
        return new File([blob], `${variant}-fixture.png`, {
          type: "image/png",
        });
      }
    }
  }
  return new File([FALLBACK_PNG_BYTES], `${variant}-fixture.png`, {
    type: "image/png",
  });
}

function AnalyzeForm() {
  const router = useRouter();
  const searchParams = useSearchParams();
  const htmlInputRef = useRef<HTMLInputElement>(null);
  const imgInputRef = useRef<HTMLInputElement>(null);

  const [url, setUrl] = useState("");
  const [htmlFile, setHtmlFile] = useState<File | null>(null);
  const [screenshotFile, setScreenshotFile] = useState<File | null>(null);
  const [screenshotPreview, setScreenshotPreview] = useState<string | null>(null);
  const [fixtureNote, setFixtureNote] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const prefill = searchParams.get("url");
    if (prefill && prefill.trim()) {
      setUrl(prefill.trim());
    }
  }, [searchParams]);

  const isFullMultimodal = Boolean(htmlFile && screenshotFile);
  const isPartial = Boolean((htmlFile && !screenshotFile) || (!htmlFile && screenshotFile));

  const modeLabel = isFullMultimodal
    ? "Full Multimodal"
    : isPartial
    ? "Partial · Review Required"
    : "URL-Only · Review Required";

  function handleHtmlSelect(file: File | null) {
    setError(null);
    setFixtureNote(null);
    if (!file) {
      setHtmlFile(null);
      return;
    }
    const lower = file.name.toLowerCase();
    if (!lower.endsWith(".html") && !lower.endsWith(".htm") && !lower.endsWith(".txt")) {
      setError("HTML upload must be .html, .htm, or .txt.");
      return;
    }
    if (file.size === 0 || file.size > MAX_HTML_BYTES) {
      setError("HTML file must be non-empty and under 2 MB.");
      return;
    }
    setHtmlFile(file);
  }

  function handleImageSelect(file: File | null) {
    setError(null);
    setFixtureNote(null);
    if (screenshotPreview) {
      URL.revokeObjectURL(screenshotPreview);
      setScreenshotPreview(null);
    }
    if (!file) {
      setScreenshotFile(null);
      return;
    }
    const lower = file.name.toLowerCase();
    if (
      !lower.endsWith(".png") &&
      !lower.endsWith(".jpg") &&
      !lower.endsWith(".jpeg") &&
      !lower.endsWith(".webp")
    ) {
      setError("Screenshot must be PNG, JPEG, or WEBP.");
      return;
    }
    if (file.size === 0 || file.size > MAX_IMAGE_BYTES) {
      setError("Screenshot must be non-empty and under 10 MB.");
      return;
    }
    setScreenshotFile(file);
    setScreenshotPreview(URL.createObjectURL(file));
  }

  async function loadSampleFixture(variant: "phishing" | "legitimate") {
    setError(null);
    if (screenshotPreview) {
      URL.revokeObjectURL(screenshotPreview);
      setScreenshotPreview(null);
    }

    if (variant === "phishing") {
      setUrl(
        "http://secure-account-verify.login-session-check.example/auth/update.php?token=9182"
      );
      const htmlContent =
        "<html><head><title>Sign in to verify your account</title></head><body><form action='http://collect.example/submit' method='post'><input type='password' name='pwd'/><button>Verify Now</button></form></body></html>";
      setHtmlFile(
        new File([htmlContent], "phishing-fixture.html", { type: "text/html" })
      );
      setFixtureNote("Loaded synthetic phishing demo fixture (runs live ML inference).");
    } else {
      setUrl("https://docs.python.org/3/library/urllib.parse.html");
      const htmlContent =
        "<html><head><title>urllib.parse — Parse URLs into components</title></head><body><main><h1>urllib.parse</h1><p>Standard library URL parsing module documentation.</p><a href='/3/library/index.html'>Index</a></main></body></html>";
      setHtmlFile(
        new File([htmlContent], "legitimate-fixture.html", { type: "text/html" })
      );
      setFixtureNote("Loaded synthetic legitimate demo fixture (runs live ML inference).");
    }

    const imgFile = await buildFixtureScreenshot(variant);
    setScreenshotFile(imgFile);
    setScreenshotPreview(URL.createObjectURL(imgFile));
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    const trimmed = url.trim();
    if (!trimmed) {
      setError("Please enter a URL to analyse.");
      return;
    }
    if (/\s/.test(trimmed)) {
      setError("URL cannot contain whitespace.");
      return;
    }

    setSubmitting(true);
    try {
      const result = await apiClient.analyzeWebpage({
        url: trimmed,
        htmlFile,
        screenshotFile,
      });
      router.push(`/analysis/${result.analysis_id}`);
    } catch (err) {
      setError(
        err instanceof ApiError ? err.message : "Failed to run analysis."
      );
      setSubmitting(false);
    }
  }

  return (
    <div className="mx-auto max-w-2xl">
      <Card>
        <CardHeader
          title="Analyse Webpage"
          description="Static offline ML inspection (URLs are never fetched remotely)."
          action={
            <Badge
              className={
                isFullMultimodal
                  ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                  : "border-slate-200 bg-slate-100 text-slate-700"
              }
            >
              {modeLabel}
            </Badge>
          }
        />
        <CardContent>
          <form onSubmit={handleSubmit} className="space-y-5">
            <div>
              <label
                htmlFor="url-input"
                className="block text-xs font-medium text-slate-700"
              >
                Target URL <span className="text-rose-600">*</span>
              </label>
              <div className="mt-1.5 flex flex-col gap-2 sm:flex-row">
                <input
                  id="url-input"
                  type="text"
                  value={url}
                  onChange={(e) => setUrl(e.target.value)}
                  placeholder="https://example-login.com/signin"
                  className="h-10 flex-1 rounded-md border border-slate-300 bg-white px-3.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-blue-600 focus:outline-none focus:ring-2 focus:ring-blue-600/15"
                  required
                />
                <Button type="submit" size="lg" disabled={submitting}>
                  {submitting ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" /> Analysing...
                    </>
                  ) : (
                    <>
                      <ScanSearch className="h-4 w-4" /> Analyse
                    </>
                  )}
                </Button>
              </div>
              <div className="mt-2.5 flex flex-wrap items-center gap-2 text-[11px] text-slate-500">
                <span className="inline-flex items-center gap-1 font-medium text-slate-600">
                  <FlaskConical className="h-3 w-3" /> Demo fixtures:
                </span>
                <button
                  type="button"
                  onClick={() => void loadSampleFixture("phishing")}
                  className="rounded border border-slate-200 bg-slate-50 px-2 py-0.5 font-medium text-slate-700 hover:bg-slate-100"
                >
                  Load Phishing Sample
                </button>
                <button
                  type="button"
                  onClick={() => void loadSampleFixture("legitimate")}
                  className="rounded border border-slate-200 bg-slate-50 px-2 py-0.5 font-medium text-slate-700 hover:bg-slate-100"
                >
                  Load Legitimate Sample
                </button>
                {fixtureNote && (
                  <span className="text-blue-700">{fixtureNote}</span>
                )}
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  handleHtmlSelect(e.dataTransfer.files?.[0] ?? null);
                }}
                className="flex flex-col justify-between rounded-lg border border-dashed border-slate-300 bg-slate-50/40 p-4"
              >
                <div className="flex items-center justify-between text-xs">
                  <span className="inline-flex items-center gap-1.5 font-medium text-slate-800">
                    <FileCode2 className="h-4 w-4 text-blue-700" />
                    HTML File (Optional)
                  </span>
                  <span className="text-[11px] text-slate-400">2 MB</span>
                </div>

                {htmlFile ? (
                  <div className="mt-3 flex items-center justify-between rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs">
                    <span className="truncate text-slate-800">
                      {htmlFile.name}
                    </span>
                    <button
                      type="button"
                      onClick={() => handleHtmlSelect(null)}
                      className="ml-2 text-rose-600 hover:text-rose-800"
                      aria-label="Remove HTML file"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ) : (
                  <div className="mt-3">
                    <input
                      ref={htmlInputRef}
                      type="file"
                      accept=".html,.htm,.txt"
                      className="hidden"
                      onChange={(e) =>
                        handleHtmlSelect(e.target.files?.[0] ?? null)
                      }
                    />
                    <Button
                      type="button"
                      variant="outline"
                      size="sm"
                      onClick={() => htmlInputRef.current?.click()}
                    >
                      <Upload className="h-3.5 w-3.5" /> Upload HTML
                    </Button>
                  </div>
                )}
              </div>

              <div
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  handleImageSelect(e.dataTransfer.files?.[0] ?? null);
                }}
                className="flex flex-col justify-between rounded-lg border border-dashed border-slate-300 bg-slate-50/40 p-4"
              >
                <div className="flex items-center justify-between text-xs">
                  <span className="inline-flex items-center gap-1.5 font-medium text-slate-800">
                    <ImageIcon className="h-4 w-4 text-blue-700" />
                    Screenshot (Optional)
                  </span>
                  <span className="text-[11px] text-slate-400">10 MB</span>
                </div>

                {screenshotFile ? (
                  <div className="mt-3 space-y-2">
                    {screenshotPreview && (
                      <img
                        src={screenshotPreview}
                        alt="Screenshot preview"
                        className="max-h-20 w-full rounded border border-slate-200 object-cover"
                      />
                    )}
                    <div className="flex items-center justify-between rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs">
                      <span className="truncate text-slate-800">
                        {screenshotFile.name}
                      </span>
                      <button
                        type="button"
                        onClick={() => handleImageSelect(null)}
                        className="ml-2 text-rose-600 hover:text-rose-800"
                        aria-label="Remove screenshot file"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                ) : (
                  <div className="mt-3">
                    <input
                      ref={imgInputRef}
                      type="file"
                      accept=".png,.jpg,.jpeg,.webp"
                      className="hidden"
                      onChange={(e) =>
                        handleImageSelect(e.target.files?.[0] ?? null)
                      }
                    />
                    <Button
                      type="button"
                      variant="outline"
                      size="sm"
                      onClick={() => imgInputRef.current?.click()}
                    >
                      <Upload className="h-3.5 w-3.5" /> Upload Image
                    </Button>
                  </div>
                )}
              </div>
            </div>

            {error && <AlertBanner tone="error" message={error} />}
          </form>
        </CardContent>
      </Card>
    </div>
  );
}

export default function AnalyzePage() {
  return (
    <Suspense fallback={<div className="mx-auto max-w-2xl h-72" />}>
      <AnalyzeForm />
    </Suspense>
  );
}
