import { describe, expect, it } from 'vitest';
import { scaleBox } from './scaling';

describe('scaleBox', () => {
  it('scales original pixel boxes proportionally to rendered image dimensions', () => {
    const scaled = scaleBox(
      { x1: 100, y1: 200, x2: 500, y2: 400 },
      { width: 1280, height: 960 },
      { width: 640, height: 480 },
    );

    expect(scaled).toEqual({
      left: 50,
      top: 100,
      width: 200,
      height: 100,
    });
  });

  it('clamps out-of-bounds coordinates and handles zero dimensions safely', () => {
    expect(
      scaleBox(
        { x1: -20, y1: 10, x2: 2000, y2: 1000 },
        { width: 1000, height: 500 },
        { width: 300, height: 150 },
      ),
    ).toEqual({
      left: 0,
      top: 3,
      width: 300,
      height: 147,
    });

    expect(
      scaleBox(
        { x1: 10, y1: 10, x2: 50, y2: 50 },
        { width: 0, height: 500 },
        { width: 300, height: 150 },
      ),
    ).toEqual({ left: 0, top: 0, width: 0, height: 0 });
  });
});
