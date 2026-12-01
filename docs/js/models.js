// Inference for the three exported models. Pure math, no DOM, so Node can test it too.
//
// Every model takes x: 784 numbers (28x28 row-major, white on black, values 0..1).
const N_PIXELS = 784;
const toArray = (f) => Float32Array.from(f.data);
export function parseModel(json) {
    if (json.type === "projection") {
        return {
            kind: "projection",
            mean: toArray(json.mean),
            weights: toArray(json.weights),
            centroids: toArray(json.centroids),
            nDirs: json.weights.shape[0],
        };
    }
    if (json.type === "per_digit_pca") {
        return { kind: "per_digit_pca", bases: toArray(json.bases), m: json.bases.shape[1] };
    }
    throw new Error(`Unknown model type: ${json.type}`);
}
export async function loadModel(url) {
    const res = await fetch(url);
    if (!res.ok)
        throw new Error(`Could not load ${url} (${res.status})`);
    return parseModel(await res.json());
}
/** The 9 numbers for a projection model: z_j = sum_i W[j,i] (x_i - mean_i). */
export function project(model, x) {
    const z = new Float32Array(model.nDirs);
    for (let j = 0; j < model.nDirs; j++) {
        const row = j * N_PIXELS;
        let s = 0;
        for (let i = 0; i < N_PIXELS; i++)
            s += model.weights[row + i] * (x[i] - model.mean[i]);
        z[j] = s;
    }
    return z;
}
function rank(scores, higherIsBetter) {
    const idx = scores.map((_, d) => d);
    return idx.sort((a, b) => (higherIsBetter ? scores[b] - scores[a] : scores[a] - scores[b]));
}
export function predict(model, x) {
    let ranking;
    if (model.kind === "projection") {
        const z = project(model, x);
        const dist = Array.from({ length: 10 }, (_, c) => {
            let s = 0;
            for (let j = 0; j < model.nDirs; j++)
                s += (z[j] - model.centroids[c * model.nDirs + j]) ** 2;
            return s;
        });
        ranking = rank(dist, false); // smallest distance first
    }
    else {
        const scores = Array.from({ length: 10 }, (_, d) => {
            let total = 0;
            for (let k = 0; k < model.m; k++) {
                const row = (d * model.m + k) * N_PIXELS;
                let s = 0;
                for (let i = 0; i < N_PIXELS; i++)
                    s += model.bases[row + i] * x[i];
                total += s * s;
            }
            return total;
        });
        ranking = rank(scores, true); // best rebuild first
    }
    return { label: ranking[0], ranking };
}
/**
 * Exact pixel contributions to "digit a rather than digit b" for a projection model.
 * (distance to b) - (distance to a) = 2 * sum_i (x_i - mean_i) * w_i + constant,
 * where w = W^T (centroid_a - centroid_b). Positive values favor a.
 */
export function contributions(model, x, a, b) {
    const out = new Float32Array(N_PIXELS);
    for (let j = 0; j < model.nDirs; j++) {
        const diff = model.centroids[a * model.nDirs + j] - model.centroids[b * model.nDirs + j];
        const row = j * N_PIXELS;
        for (let i = 0; i < N_PIXELS; i++)
            out[i] += model.weights[row + i] * diff;
    }
    for (let i = 0; i < N_PIXELS; i++)
        out[i] *= 2 * (x[i] - model.mean[i]);
    return out;
}
