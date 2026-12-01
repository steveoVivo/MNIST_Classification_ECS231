// Turn a drawing into an MNIST-style 28x28 image.
//
// MNIST digits were prepared like this: crop to the ink, scale so the longer side
// is 20 pixels (keeping the shape), then place in a 28x28 box so the ink's center
// of mass sits at the middle. The models only work well if drawings get the same treatment.
const SIZE = 28;
const BOX = 20;
/** Returns 784 values in 0..1 (white ink on black), or null if the canvas is empty. */
export function toMnist(src) {
    const w = src.width, h = src.height;
    const pixels = src.getContext("2d").getImageData(0, 0, w, h).data;
    // Bounding box and center of mass of the ink (red channel = brightness).
    let minX = w, minY = h, maxX = -1, maxY = -1, mass = 0, sx = 0, sy = 0;
    for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
            const v = pixels[(y * w + x) * 4];
            if (v > 20) {
                if (x < minX)
                    minX = x;
                if (x > maxX)
                    maxX = x;
                if (y < minY)
                    minY = y;
                if (y > maxY)
                    maxY = y;
            }
            mass += v;
            sx += v * x;
            sy += v * y;
        }
    }
    if (maxX < 0)
        return null;
    const bw = maxX - minX + 1, bh = maxY - minY + 1;
    const scale = BOX / Math.max(bw, bh);
    // Place the scaled crop so its center of mass lands at (14, 14).
    const ox = SIZE / 2 - (sx / mass - minX) * scale;
    const oy = SIZE / 2 - (sy / mass - minY) * scale;
    // Shrink by area averaging: each canvas pixel covers scale^2 of a small pixel,
    // and its brightness is spread over the (up to) 4 small pixels it lands on.
    // Done by hand so every browser gives the same result.
    const x = new Float32Array(SIZE * SIZE);
    const weight = scale * scale / 255;
    for (let y = minY; y <= maxY; y++) {
        for (let xx = minX; xx <= maxX; xx++) {
            const v = pixels[(y * w + xx) * 4];
            if (v === 0)
                continue;
            const tx = ox + (xx + 0.5 - minX) * scale - 0.5;
            const ty = oy + (y + 0.5 - minY) * scale - 0.5;
            const x0 = Math.floor(tx), y0 = Math.floor(ty);
            const fx = tx - x0, fy = ty - y0;
            splat(x, x0, y0, v * weight * (1 - fx) * (1 - fy));
            splat(x, x0 + 1, y0, v * weight * fx * (1 - fy));
            splat(x, x0, y0 + 1, v * weight * (1 - fx) * fy);
            splat(x, x0 + 1, y0 + 1, v * weight * fx * fy);
        }
    }
    for (let i = 0; i < x.length; i++)
        x[i] = Math.min(1, x[i]);
    return x;
}
function splat(img, x, y, v) {
    if (x >= 0 && x < SIZE && y >= 0 && y < SIZE)
        img[y * SIZE + x] += v;
}
