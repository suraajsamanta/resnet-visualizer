import assert from "node:assert/strict";
import { chromium } from "playwright";

const browser = await chromium.launch(
  process.env.CHROME ? { channel: "chrome" } : {},
);
try {
  const page = await browser.newPage();
  page.setDefaultTimeout(15000);
  const errors = [];
  page.on("pageerror", (error) => errors.push(error.message));
  page.on("response", (response) => {
    if (!response.ok()) errors.push(response.url());
  });
  const base = process.env.DEMO_URL || "http://127.0.0.1:8000/";
  await page.goto(base);
  const firstMap = page.locator("#grid button").first();
  await firstMap.waitFor();
  const predictions = page.locator("#pred");
  const baseline = await predictions.innerText();
  assert.match(baseline, /Egyptian cat/);
  const requests = [];
  page.on("request", (request) => {
    if (/^https?:/.test(request.url())) requests.push(request.url());
  });

  for (const [index, channels] of [
    64, 64, 64, 128, 128, 256, 256, 512, 512,
  ].entries()) {
    await page.locator("#ticks button").nth(index).click();
    const size = 112 / 2 ** Math.ceil(index / 2);
    assert.equal(
      await page.locator("#shape").innerText(),
      channels + " channels · " + size + " × " + size,
    );
  }
  const photo = () =>
    page.locator("#photo").evaluate((canvas) => canvas.toDataURL());
  const input = await photo();
  await page.check("#heat");
  assert.notEqual(await photo(), input);
  await page.uncheck("#heat");
  assert.equal(await photo(), input);
  await firstMap.click();
  assert.ok(await page.locator("#detail").isVisible());
  await page.click("#close");
  await page.uncheck("#skip");
  await firstMap.waitFor();
  assert.notEqual(await predictions.innerText(), baseline);
  await page.check("#skip");
  await firstMap.waitFor();
  assert.equal(await predictions.innerText(), baseline);

  // Use a second, generated image so this test needs no personal files.
  const png = await page.evaluate(() => {
    const canvas = document.createElement("canvas");
    canvas.getContext("2d").fillRect(0, 0, canvas.width, canvas.height);
    return canvas.toDataURL().split(",")[1];
  });
  await page.locator("#file").setInputFiles({
    name: "black.png",
    mimeType: "image/png",
    buffer: Buffer.from(png, "base64"),
  });
  await page.waitForFunction(
    (before) =>
      document.querySelector("#pred").innerText.length > 0 &&
      document.querySelector("#pred").innerText !== before,
    baseline,
  );
  assert.deepEqual(requests, []);
  assert.deepEqual(errors, []);
  console.log(
    "Passed all nine layer shapes, heatmap, channel detail, shortcuts and local upload.",
  );
} finally {
  await browser.close();
}
