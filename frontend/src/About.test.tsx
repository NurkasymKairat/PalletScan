import { render, screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it } from 'vitest';
import App from './App';

describe('about window', () => {
  it('opens from the header with the promo video and closes again', async () => {
    render(<App />);
    expect(screen.queryByTestId('about-dialog')).toBeNull();
    await userEvent.click(screen.getByTestId('about-open'));
    const video = screen.getByTestId('about-video');
    expect(video.getAttribute('src')).toBe('/promo.mp4');
    expect(video.getAttribute('preload')).toBe('none');   // not downloaded until played
    expect(screen.getByTestId('about-dialog').textContent).toContain('PalletScan');
    await userEvent.click(screen.getByTestId('about-close'));
    expect(screen.queryByTestId('about-dialog')).toBeNull();
  });
});
