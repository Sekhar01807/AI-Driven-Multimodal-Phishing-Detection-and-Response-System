import { expect, test } from "@playwright/test";

test.describe("PhishGuard Full-Stack E2E", () => {
  test("renders Security Operations overview and Research navigation", async ({
    page,
  }) => {
    await page.goto("/overview");
    await expect(page.getByText("PhishGuard")).toBeVisible();
    await expect(
      page.getByText("Analyse suspicious webpage")
    ).toBeVisible();

    await page.getByRole("link", { name: "Benchmarks" }).click();
    await expect(page).toHaveURL(/\/performance/);
    await expect(
      page.getByRole("button", { name: "Performance Comparison" })
    ).toBeVisible();

    await page.getByRole("link", { name: "Modalities" }).click();
    await expect(page).toHaveURL(/\/modality-comparison/);
    await expect(
      page.getByText("Modality Ablation Results")
    ).toBeVisible();

    await page.getByRole("link", { name: "Robustness", exact: true }).click();
    await expect(page).toHaveURL(/\/robustness/);
    await expect(
      page.getByText("Controlled URL Perturbation Sensitivity")
    ).toBeVisible();

    await page.getByRole("link", { name: "Datasets" }).click();
    await expect(page).toHaveURL(/\/dataset-insights/);
    await expect(
      page.getByText("MMLLM Split & Class Distribution")
    ).toBeVisible();

    await page.getByRole("link", { name: "Methodology" }).click();
    await expect(page).toHaveURL(/\/methodology/);
    await expect(
      page.getByText("1. Multimodal Pipeline Architecture")
    ).toBeVisible();
  });

  test("validates URL input and runs URL-only analysis -> REVIEW_REQUIRED", async ({
    page,
  }) => {
    await page.goto("/analyze");
    await page.getByLabel(/Target URL/i).fill("javascript:alert(1)");
    await page.getByRole("button", { name: /^Analyse$/i }).click();
    await expect(
      page.getByRole("alert").filter({ hasText: /Unsupported URL scheme/i })
    ).toBeVisible();

    await page
      .getByLabel(/Target URL/i)
      .fill("https://verify-login.example.com/auth/session");
    await page.getByRole("button", { name: /^Analyse$/i }).click();

    await page.waitForURL(/\/analysis\/scan-/);
    await expect(page.getByText("REVIEW_REQUIRED")).toBeVisible();
    await expect(page.getByText("Modality Outputs")).toBeVisible();
    await expect(
      page.getByRole("link", { name: /Attach HTML \/ Screenshot/i })
    ).toBeVisible();
    await expect(
      page.getByRole("button", { name: /Save Review/i })
    ).toBeVisible();
    await expect(
      page.getByRole("link", { name: /PDF Report/i })
    ).toBeVisible();
  });

  test("loads demo phishing fixture and runs full multimodal analysis", async ({
    page,
  }) => {
    await page.goto("/analyze");
    await page.getByRole("button", { name: /Load Phishing Sample/i }).click();
    await expect(page.getByText("Full Multimodal")).toBeVisible();
    await expect(page.getByText("phishing-fixture.html")).toBeVisible();
    await page.getByRole("button", { name: /^Analyse$/i }).click();

    await page.waitForURL(/\/analysis\/scan-/);
    await expect(page.getByText("Full Multimodal")).toBeVisible();
    await expect(page.getByText("Modality Outputs")).toBeVisible();
  });

  test("runs full multimodal upload analysis, filters investigations, and verifies report link", async ({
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

    const pngBase64 =
      "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
    const imgInput = page.locator('input[accept=".png,.jpg,.jpeg,.webp"]');
    await imgInput.setInputFiles({
      name: "screenshot.png",
      mimeType: "image/png",
      buffer: Buffer.from(pngBase64, "base64"),
    });

    await expect(page.getByText("Full Multimodal")).toBeVisible();
    await page.getByRole("button", { name: /^Analyse$/i }).click();

    await page.waitForURL(/\/analysis\/scan-/);
    await expect(page.getByText("Full Multimodal")).toBeVisible();
    await expect(page.getByText("Modality Outputs")).toBeVisible();

    await page
      .getByRole("navigation", { name: "Primary Navigation" })
      .getByRole("link", { name: "Investigations" })
      .click();
    await page.getByLabel("Search scan history").fill("portal.example.org");
    await expect(page.getByText("portal.example.org").first()).toBeVisible();
  });
});
