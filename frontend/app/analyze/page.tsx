"use client";

import React, { useRef, useState } from "react";
import { useRouter } from "next/navigation";
import {
  FileCode2,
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

export default function AnalyzePage() {
  const router = useRouter();
  const htmlInputRef = useRef<HTMLInputElement>(null);
  const imgInputRef = useRef<HTMLInputElement>(null);

  const [url, setUrl] = useState("");
  const [htmlFile, setHtmlFile] = useState<File | null>(null);
  const [screenshotFile, setScreenshotFile] = useState<File | null>(null);
  const [screenshotPreview, setScreenshotPreview] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const isFullMultimodal = Boolean(htmlFile && screenshotFile);
  const isPartial = Boolean((htmlFile && !screenshotFile) || (!htmlFile && screenshotFile));

  const detectedModeLabel = isFullMultimodal
    ? "Full Multimodal (URL + HTML + Visual)"
    : isPartial
    ? "Partial Multimodal (REVIEW_REQUIRED)"
    : "URL-Only (REVIEW_REQUIRED)";

  function handleHtmlSelect(file: File | null) {
    setError(null);
    if (!file) {
      setHtmlFile(null);
      return;
    }
    const lower = file.name.toLowerCase();
    if (!lower.endsWith(".html") && !lower.endsWith(".htm") && !lower.endsWith(".txt")) {
      setError("HTML upload must be a .html, .htm, or .txt file.");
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
      setError("Screenshot upload must be PNG, JPEG, or WEBP.");
      return;
    }
    if (file.size === 0 || file.size > MAX_IMAGE_BYTES) {
      setError("Screenshot file must be non-empty and under 10 MB.");
      return;
    }
    setScreenshotFile(file);
    setScreenshotPreview(URL.createObjectURL(file));
  }

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    setError(null);
    const trimmed = url.trim();
    if (!trimmed) {
      setError("Please enter a webpage URL to analyze.");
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
      if (err instanceof ApiError) {
        setError(err.message);
      } else {
        setError("Unexpected error submitting analysis.");
      }
      setSubmitting(false);
    }
  }

  return (
    <div className="mx-auto max-w-3xl space-y-5">
      <div>
        <h1 className="text-lg font-semibold tracking-tight text-slate-900">
          Analyse Webpage
        </h1>
        <p className="mt-0.5 text-xs text-slate-500">
          Submit a suspicious URL and optional HTML/screenshot evidence to run
          PhishGuard&apos;s multimodal ML models offline.
        </p>
      </div>

      <Card>
        <CardHeader
          title="Evidence Submission"
          description="URLs are analyzed locally without remote crawling; uploaded HTML is never executed."
          action={
            <Badge
              className={
                isFullMultimodal
                  ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                  : "border-slate-200 bg-slate-100 text-slate-700"
              }
            >
              {detectedModeLabel}
            </Badge>
          }
        />
        <CardContent>
          <form onSubmit={handleSubmit} className="space-y-5">
            {/* Primary URL Input */}
            <div>
              <label
                htmlFor="url-input"
                className="block text-xs font-semibold text-slate-700"
              >
                Target URL <span className="text-rose-600">*</span>
              </label>
              <div className="mt-1.5 flex flex-col gap-2 sm:flex-row">
                <input
                  id="url-input"
                  type="text"
                  value={url}
                  onChange={(e) => setUrl(e.target.value)}
                  placeholder="https://example-login-portal.com/signin?session=1"
                  className="h-10 flex-1 rounded-md border border-slate-300 bg-white px-3.5 text-sm text-slate-900 placeholder:text-slate-400 focus:border-blue-600 focus:outline-none focus:ring-2 focus:ring-blue-600/15"
                  required
                />
                <Button
                  type="submit"
                  size="lg"
                  disabled={submitting}
                  className="shrink-0"
                >
                  {submitting ? (
                    <>
                      <Loader2 className="h-4 w-4 animate-spin" /> Analysing...
                    </>
                  ) : (
                    <>
                      <ScanSearch className="h-4 w-4" /> Run Multimodal Analysis
                    </>
                  )}
                </Button>
              </div>
              <p className="mt-1 text-[11px] text-slate-400">
                Supports http/https URLs up to 2,048 characters.
              </p>
            </div>

            {/* Available Modality Indicators */}
            <div className="flex flex-wrap items-center gap-2 rounded-md border border-slate-200 bg-slate-50/70 px-3.5 py-2 text-xs">
              <span className="font-medium text-slate-600">
                Active Evidence:
              </span>
              <Badge className="border-emerald-200 bg-emerald-50 text-emerald-700">
                URL: Required
              </Badge>
              <Badge
                className={
                  htmlFile
                    ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                    : "border-slate-200 bg-white text-slate-500"
                }
              >
                HTML: {htmlFile ? "Attached" : "Not attached"}
              </Badge>
              <Badge
                className={
                  screenshotFile
                    ? "border-emerald-200 bg-emerald-50 text-emerald-700"
                    : "border-slate-200 bg-white text-slate-500"
                }
              >
                Visual: {screenshotFile ? "Attached" : "Not attached"}
              </Badge>
            </div>

            {/* Optional HTML & Screenshot Dropzones */}
            <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
              <div
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  handleHtmlSelect(e.dataTransfer.files?.[0] ?? null);
                }}
                className="flex flex-col justify-between rounded-lg border border-dashed border-slate-300 bg-slate-50/50 p-4 transition-colors hover:border-slate-400"
              >
                <div>
                  <div className="flex items-center justify-between">
                    <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-800">
                      <FileCode2 className="h-4 w-4 text-blue-700" />
                      HTML Source (Optional)
                    </span>
                    <span className="text-[11px] text-slate-400">Max 2 MB</span>
                  </div>
                  <p className="mt-1 text-xs text-slate-500">
                    Drop a `.html` or `.htm` file to enable the HTML Random Forest
                    model.
                  </p>
                </div>

                {htmlFile ? (
                  <div className="mt-4 flex items-center justify-between rounded-md border border-slate-200 bg-white px-3 py-2 text-xs">
                    <span className="truncate font-medium text-slate-800">
                      {htmlFile.name} ({(htmlFile.size / 1024).toFixed(1)} KB)
                    </span>
                    <button
                      type="button"
                      onClick={() => handleHtmlSelect(null)}
                      className="ml-2 text-rose-600 hover:text-rose-800"
                      aria-label="Remove HTML file"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </div>
                ) : (
                  <div className="mt-4">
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
                      <Upload className="h-3.5 w-3.5" /> Select HTML File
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
                className="flex flex-col justify-between rounded-lg border border-dashed border-slate-300 bg-slate-50/50 p-4 transition-colors hover:border-slate-400"
              >
                <div>
                  <div className="flex items-center justify-between">
                    <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-800">
                      <ImageIcon className="h-4 w-4 text-blue-700" />
                      Screenshot Image (Optional)
                    </span>
                    <span className="text-[11px] text-slate-400">
                      Max 10 MB
                    </span>
                  </div>
                  <p className="mt-1 text-xs text-slate-500">
                    Drop a PNG, JPEG, or WEBP capture to enable the Visual
                    Random Forest model.
                  </p>
                </div>

                {screenshotFile ? (
                  <div className="mt-4 space-y-2">
                    {screenshotPreview && (
                      <img
                        src={screenshotPreview}
                        alt="Uploaded screenshot preview"
                        className="max-h-24 w-full rounded-md border border-slate-200 object-cover"
                      />
                    )}
                    <div className="flex items-center justify-between rounded-md border border-slate-200 bg-white px-3 py-2 text-xs">
                      <span className="truncate font-medium text-slate-800">
                        {screenshotFile.name} (
                        {(screenshotFile.size / 1024).toFixed(1)} KB)
                      </span>
                      <button
                        type="button"
                        onClick={() => handleImageSelect(null)}
                        className="ml-2 text-rose-600 hover:text-rose-800"
                        aria-label="Remove screenshot file"
                      >
                        <Trash2 className="h-4 w-4" />
                      </button>
                    </div>
                  </div>
                ) : (
                  <div className="mt-4">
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
                      <Upload className="h-3.5 w-3.5" /> Select Screenshot
                    </Button>
                  </div>
                )}
              </div>
            </div>

            {error && (
              <AlertBanner tone="error" title="Validation Error" message={error} />
            )}

            {!isFullMultimodal && (
              <AlertBanner
                tone="info"
                message="Incomplete submissions (URL-only or missing one upload) execute all supplied branches without weight renormalization and route to REVIEW_REQUIRED."
              />
            )}
          </form>
        </CardContent>
      </Card>
    </div>
  );
}
