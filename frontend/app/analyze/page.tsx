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

  const modeLabel = isFullMultimodal
    ? "Full Multimodal"
    : isPartial
    ? "Partial · Review Required"
    : "URL-Only · Review Required";

  function handleHtmlSelect(file: File | null) {
    setError(null);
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
