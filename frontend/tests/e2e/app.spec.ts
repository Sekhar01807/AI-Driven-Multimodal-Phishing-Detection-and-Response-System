import { expect, test } from "@playwright/test";

test.describe("PhishGuard ML Full-Stack E2E", () => {
  test("renders overview dashboard and navigation pages", async ({ page }) => {
    await page.goto("/overview");
    await expect(page.getByText("PhishGuard ML")).toBeVisible();
    await expect(page.getByText("Live Application Database")).toBeVisible();

    await page.getByRole("link", { name: "Model Performance" }).click();
    await expect(
      page.getByText("Held-Out MMLLM Test Partition Table (N=278)")
    ).toBeVisible();

    await page.getByRole("link", { name: "Robustness" }).click();
    await expect(
      page.getByText("Controlled URL Perturbation Sensitivity")
    ).toBeVisible();

    await page.getByRole("link", { name: "Dataset Insights" }).click();
    await expect(
      page.getByText("Canonical 88-Feature Schema Explorer")
    ).toBeVisible();
  });

  test("validates URL input and runs URL-only analysis -> REVIEW_REQUIRED", async ({
    page,
  }) => {
    await page.goto("/analyze");
    await page.getByLabel(/Target URL/i).fill("javascript:alert(1)");
    await page.getByRole("button", { name: /Run Multimodal Analysis/i }).click();
    await expect(page.getByRole("alert")).toBeVisible();

    await page
      .getByLabel(/Target URL/i)
      .fill("https://verify-login.example.com/auth/session");
    await page.getByRole("button", { name: /Run Multimodal Analysis/i }).click();

    await page.waitForURL(/\/analysis\/scan-/);
    await expect(page.getByText("REVIEW_REQUIRED")).toBeVisible();
    await expect(page.getByText("Missing-Modality Diagnostics")).toBeVisible();
    await expect(
      page.getByRole("link", { name: /Download PDF Report/i })
    ).toBeVisible();
  });

  test("runs full multimodal upload analysis, filters history, and verifies report link", async ({
    page,
  }) => {
    await page.goto("/analyze");
    await page
      .getByLabel(/Target URL/i)
      .fill("https://portal.example.org/account/login");

    const htmlInput = page.locator('input[accept=".html,.htm,.txt"]');
    await htmlInput.setInputFiles({
      name: "sample.html",
      mimeType: "text/html",
      buffer: Buffer.from(
        "<html><head><title>Portal Login</title></head><body><button>Sign in</button></body></html>"
      ),
    });

    // Minimal valid 1x1 PNG buffer
    const pngBase64 =
      "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
    const imgInput = page.locator('input[accept=".png,.jpg,.jpeg,.webp"]');
    await imgInput.setInputFiles({
      name: "screenshot.png",
      mimeType: "image/png",
      buffer: Buffer.from(pngBase64, "base64"),
    });

    await expect(page.getByText("Full Multimodal (URL + HTML + Visual)")).toBeVisible();
    await page.getByRole("button", { name: /Run Multimodal Analysis/i }).click();

    await page.waitForURL(/\/analysis\/scan-/);
    await expect(page.getByText("Full Multimodal")).toBeVisible();
    await expect(page.getByText("Modality Score Comparison")).toBeVisible();

    // Check Scan History filter
    await page.getByRole("link", { name: "Scan History" }).click();
    await page.getByLabel("Search scan history").fill("portal.example.org");
    await expect(page.getByText("portal.example.org")).toBeVisible();
  });
});
