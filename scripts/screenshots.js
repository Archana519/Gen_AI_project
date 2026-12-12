// Capture application screenshots (Streamlit must be running on :8501).
//   streamlit run app.py --server.headless true &
//   node scripts/screenshots.js
const { chromium } = require('playwright');
const path = require('path');
const OUT = path.join(__dirname, '..', 'docs', 'screenshots');
const SYSTEM = process.argv[2] || 'Cost-aware router (single first, escalate to team)';
(async () => {
  const b = await chromium.launch();
  const page = await b.newPage({ viewport: { width: 1400, height: 1000 }, deviceScaleFactor: 2 });
  await page.goto(process.env.APP_URL || 'http://localhost:8501');
  await page.getByText('Run agents').waitFor({ timeout: 120000 });
  await page.getByText(SYSTEM, { exact: true }).click();
  await page.screenshot({ path: path.join(OUT, 'app_home.png'), fullPage: true });
  await page.getByText('Run agents').click();
  await page.getByText('Final solution').waitFor({ timeout: 900000 });
  await page.waitForTimeout(1500);
  await page.screenshot({ path: path.join(OUT, 'app_run.png'), fullPage: true });
  await page.getByRole('tab', { name: /Benchmark results/ }).click();
  await page.waitForTimeout(3000);
  await page.screenshot({ path: path.join(OUT, 'app_results.png'), fullPage: true });
  await b.close();
  console.log('saved to', OUT);
})();
