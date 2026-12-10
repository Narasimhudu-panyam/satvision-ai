import { expect, test, type Page } from "@playwright/test";
import { mkdir } from "node:fs/promises";
import { dirname, resolve } from "node:path";

const projectRoot = resolve(process.cwd(), "..");
const screenshotRoot = resolve(projectRoot, "reports/generated/task008/screenshots");
const oresund = resolve(projectRoot, "data/external/task006c/sentinel2_oresund_2019-01-02.jpg");
const nirSample = resolve(projectRoot, "data/processed/probav_nir_12/train/NIR/imgset0619/LR000.png");
const demSample = resolve(projectRoot, "data/external/task006d/meteor-crater-arizona-2m-lidar-dem-sample.tif");

async function capture(page: Page, filename: string) {
  const path = resolve(screenshotRoot, filename);
  await mkdir(dirname(path), { recursive: true });
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.waitForTimeout(100);
  await page.screenshot({ path, fullPage: true, animations: "disabled" });
}

async function uploadSource(page: Page, file: string) {
  await page.getByLabel("Upload satellite image").setInputFiles(file);
  await expect(page.getByAltText("Uploaded source image display preview")).toBeVisible({ timeout: 60_000 });
}

async function finishJob(page: Page) {
  await page.getByRole("button", { name: "Process image" }).click();
  await expect(page.locator(".result-strip")).toBeVisible({ timeout: 360_000 });
  await expect(page.getByAltText("Processed image display preview")).toBeVisible({ timeout: 30_000 });
}

test("desktop RGB workflow, routes and approved reference screenshots", async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== "desktop-edge", "Real model workflow runs once on desktop.");
  test.setTimeout(900_000);

  await page.goto("/");
  await expect(page.getByRole("heading", { name: "SatVision AI" })).toBeVisible();
  await expect(page.locator(".system-card").getByText("Online", { exact: true })).toBeVisible({ timeout: 30_000 });
  await uploadSource(page, oresund);
  await page.locator(".processing-settings select").first().selectOption("realesrgan_rgb");
  await page.getByRole("button", { name: "×4" }).click();
  await finishJob(page);
  await expect(page.locator(".result-strip")).not.toContainText("PSNR");
  await capture(page, "01-homepage.png");

  await page.goto("/enhance");
  await expect(page.locator(".result-strip")).toContainText("realesrgan_rgb");
  await expect(page.getByAltText("Processed image display preview")).toBeVisible({ timeout: 30_000 });
  await capture(page, "02-enhancement-workspace-rgb.png");

  const slider = page.getByLabel("Move before and after comparison divider");
  await slider.focus();
  await page.keyboard.press("ArrowRight");
  await expect(slider).toHaveValue("51");

  const routeCaptures = [
    ["/comparison", "03-before-after-comparison.png"],
    ["/analysis", "04-analysis.png"],
    ["/models", "05-models.png"],
    ["/history", "06-history.png"],
    ["/system", "07-system.png"],
    ["/about", "08-about.png"],
  ];
  for (const [route, filename] of routeCaptures) {
    await page.goto(route);
    await expect(page.locator(".system-card").getByText("Online", { exact: true })).toBeVisible({ timeout: 30_000 });
    await page.waitForTimeout(700);
    await capture(page, filename);
  }
  const [download] = await Promise.all([
    page.waitForEvent("download"),
    page.goto("/enhance").then(() => page.getByRole("button", { name: "Download processed image" }).click()),
  ]);
  expect(download.suggestedFilename()).toMatch(/\.jpg$/i);
});

test("confirmed NIR and GeoTIFF processing use compatible real routes", async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== "desktop-edge", "GPU workflows run once on desktop.");
  test.setTimeout(900_000);

  await page.goto("/enhance");
  await uploadSource(page, nirSample);
  const nirConfirm = page.getByRole("checkbox", { name: "I confirm this single-band image is NIR" });
  if (await nirConfirm.count()) await nirConfirm.check();
  await page.locator(".processing-settings select").first().selectOption("rrdbnet_nir");
  await page.getByRole("button", { name: "×3" }).click();
  await finishJob(page);
  await expect(page.locator(".result-strip")).toContainText("rrdbnet_nir");
  const [nirDownload] = await Promise.all([
    page.waitForEvent("download"),
    page.getByRole("button", { name: "Download processed image" }).click(),
  ]);
  expect(nirDownload.suggestedFilename()).toMatch(/\.png$/i);
  await capture(page, "workflow-nir-rrdbnet.png");

  await page.getByRole("button", { name: "Choose another" }).click();
  await uploadSource(page, demSample);
  await expect(page.getByRole("checkbox", { name: "I confirm this single-band image is NIR" })).not.toBeChecked();
  await page.getByRole("button", { name: "Interpolation" }).click();
  await page.getByRole("button", { name: "×2" }).click();
  await finishJob(page);
  await expect(page.locator(".result-strip")).toContainText("interpolation");
  const [geoTiffDownload] = await Promise.all([
    page.waitForEvent("download"),
    page.getByRole("button", { name: "Download processed image" }).click(),
  ]);
  expect(geoTiffDownload.suggestedFilename()).toMatch(/\.tif$/i);
  await page.getByRole("tab", { name: "Metadata" }).click();
  await expect(page.getByText("EPSG:32612")).toBeVisible();
  await capture(page, "workflow-geotiff-bicubic.png");
});

test("tablet upload workspace fits its viewport", async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== "tablet-edge", "Tablet layout check runs only in the tablet project.");
  test.setTimeout(120_000);
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "SatVision AI" })).toBeVisible();
  await expect(page.locator(".system-card").getByText("Online", { exact: true })).toBeVisible({ timeout: 30_000 });
  await uploadSource(page, oresund);
  await expect(page.getByLabel("Processing settings")).toBeVisible();
  const width = await page.evaluate(() => document.documentElement.scrollWidth);
  expect(width).toBeLessThanOrEqual(820);
  await capture(page, "11-tablet-enhancement.png");
});

test("mobile navigation and image preview remain usable at phone width", async ({ page }, testInfo) => {
  test.skip(testInfo.project.name !== "mobile-edge", "Mobile layout check runs only in the mobile project.");
  test.setTimeout(120_000);
  await page.goto("/");
  await expect(page.getByRole("heading", { name: "SatVision AI" })).toBeVisible();
  await expect(page.locator(".system-card").getByText("Online", { exact: true })).toBeVisible({ timeout: 30_000 });
  await capture(page, "09-mobile-homepage.png");
  const width = await page.evaluate(() => document.documentElement.scrollWidth);
  expect(width).toBeLessThanOrEqual(430);

  await page.getByRole("button", { name: "Open navigation" }).click();
  await page.getByRole("link", { name: "Enhance", exact: true }).click();
  await expect(page).toHaveURL(/\/enhance$/);
  await expect(page.getByRole("heading", { name: "Satellite image enhancement" })).toBeVisible();
  await expect(page.locator("#source-upload")).toBeAttached();
  await page.waitForTimeout(200);
  await uploadSource(page, oresund);
  await capture(page, "10-mobile-enhancement.png");
  const workspaceWidth = await page.evaluate(() => document.documentElement.scrollWidth);
  expect(workspaceWidth).toBeLessThanOrEqual(430);
});
