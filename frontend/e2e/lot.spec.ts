import { expect, test } from '@playwright/test';

test('correcting a stack adds one pallet to the lot and its price', async ({ page, request }) => {
  await page.goto('/');
  const health = await request.get('/api/health');
  expect(await health.json()).toMatchObject({
    detector: 'mock', model_mode: 'stack_block', llm_provider: 'none',
  });
  const prices = await request.get('/api/prices');
  const { unsorted_price, currency } = await prices.json();
  expect(unsorted_price).toBeGreaterThan(0);

  const png = await page.evaluate(() => {
    const canvas = document.createElement('canvas');
    canvas.width = 960;
    canvas.height = 720;
    const ctx = canvas.getContext('2d')!;
    ctx.fillStyle = '#c39363';
    for (let y = 60; y < 660; y += 60) ctx.fillRect(80, y, 800, 45);
    return canvas.toDataURL().split(',')[1];
  });
  await page.locator('input[type=file]').setInputFiles({
    name: 'synthetic.png', mimeType: 'image/png', buffer: Buffer.from(png, 'base64'),
  });
  await page.getByRole('textbox').fill('Продам 50 поддонов в Алматы за 100 000 тг');
  await page.getByRole('button', { name: 'Анализ' }).click();
  const stacks = page.getByTestId('stack-list');
  await expect(stacks).toBeVisible();
  const inputs = stacks.getByRole('spinbutton');
  const counts = await inputs.evaluateAll(nodes => nodes.map(n => (n as HTMLInputElement).valueAsNumber));
  expect(counts.length).toBeGreaterThanOrEqual(2);
  const total = counts.reduce((sum, n) => sum + n, 0);
  expect(total).toBeGreaterThan(0);

  async function checkLot(n: number) {
    await expect(page.getByTestId('hero-total')).toHaveText(String(n));
    const price = (n * unsorted_price).toLocaleString('en-US').replaceAll(',', ' ');
    await expect(page.getByTestId('suggested-price')).toHaveText(price + ' ' + currency);
  }
  await checkLot(total);
  await stacks.getByRole('button', { name: /^Увеличить/ }).first().click();
  await expect(inputs.first()).toHaveValue(String(counts[0] + 1));
  await checkLot(total + 1);
});
