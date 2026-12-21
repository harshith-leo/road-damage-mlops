// SPDX-License-Identifier: AGPL-3.0-only
import type { components } from './api.generated'

export type Detection = components['schemas']['StoredDetection']
export type Prediction = components['schemas']['Prediction']
export type ModelInfo = components['schemas']['ModelInfo']
export type ReviewUpdate = components['schemas']['ReviewUpdate']
export type DetectionList = components['schemas']['DetectionList']
export type Mode = Prediction['mode']
export type DamageClass = NonNullable<ReviewUpdate['reviewed_class']>

// Dev and production use the same origin. Vite proxies the service routes locally.
const base = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/$/, '')

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response
  try {
    response = await fetch(`${base}${path}`, init)
  } catch {
    throw new Error('Unable to reach the prediction service. Check that the API is running.')
  }
  if (!response.ok) {
    const messages: Record<number, string> = {
      413: 'This image is too large. Choose a JPEG or PNG under 10 MiB.',
      415: 'Only JPEG and PNG are accepted. Convert HEIC/HEIF photos to JPEG before uploading.',
      429: 'The demo is busy or the rate limit was reached. Please try again shortly.',
      403: 'Review writes are unavailable for this item.',
    }
    const payload = await response.json().catch(() => null)
    const detail = typeof payload?.detail === 'string' ? payload.detail : null
    throw new Error(messages[response.status] ?? detail ?? `Request failed (${response.status}).`)
  }
  return response.json() as Promise<T>
}

export const api = {
  modelInfo: () => request<ModelInfo>('/model-info'),
  async detections() {
    const first = await request<DetectionList>('/detections?limit=500')
    const items = [...first.items]
    // Keep the map bounded, even when an older local database contains many rows.
    return { items, total: first.total }
  },
  predict: (file: File, mode: Mode, location: { latitude: number; longitude: number } | null) => {
    const body = new FormData()
    body.set('file', file)
    body.set('mode', mode)
    if (location) {
      body.set('lat', String(location.latitude))
      body.set('lon', String(location.longitude))
    }
    return request<Prediction>('/predict', { method: 'POST', body })
  },
  review: (id: string, update: ReviewUpdate) => request<Detection>(`/detections/${encodeURIComponent(id)}/review`, {
    method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(update),
  }),
}
