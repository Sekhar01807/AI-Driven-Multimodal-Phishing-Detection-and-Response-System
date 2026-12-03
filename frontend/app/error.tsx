"use client";

import React from "react";
import { AlertBanner, Button } from "@/components/ui/primitives";

export default function GlobalError({
  error,
  reset,
}: {
  error: Error & { digest?: string };
  reset: () => void;
}) {
  return (
    <div className="mx-auto max-w-xl space-y-4 py-12">
      <AlertBanner
        tone="error"
        title="Application Rendering Error"
        message={error.message || "An unexpected error occurred in the UI."}
      />
      <Button onClick={() => reset()} variant="outline" size="sm">
        Retry Page
      </Button>
    </div>
  );
}
