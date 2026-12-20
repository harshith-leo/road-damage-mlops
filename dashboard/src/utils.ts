// SPDX-License-Identifier: AGPL-3.0-only
import exifr from 'exifr'
import type { DamageClass, Detection } from './api'

export type Coordinates = { latitude: number; longitude: number }
export const classLabels: Record<DamageClass, string> = {
  D00: 'Longitudinal crack', D10: 'Transverse crack', D20: 'Alligator crack', D40: 'Pothole',
}
export const classCodes = Object.keys(classLabels) as DamageClass[]
export const severityColors = { low: '#16856a', medium: '#d18a22', high: '#c54f45' } as const
export const classLabel = (code: string) => classLabels[code as DamageClass] ?? code

export function validGPS(value: unknown): Coordinates | null {
  if (!value || typeof value !== 'object') return null
  const { latitude, longitude } = value as Partial<Coordinates>
  if (typeof latitude !== 'number' || typeof longitude !== 'number' || !Number.isFinite(latitude) || !Number.isFinite(longitude) ||
      Math.abs(latitude) > 90 || Math.abs(longitude) > 180) return null
  return { latitude, longitude }
}

export async function readPhotoGPS(file: Blob): Promise<Coordinates | null> {
  try {
    return validGPS(await exifr.gps(await file.arrayBuffer()))
  } catch {
    return null
  }
}

export function validateFile(file: Pick<File, 'name' | 'type' | 'size'>): string | null {
  if (/\.(heic|heif)$/i.test(file.name) || /hei[cf]/i.test(file.type)) return 'HEIC/HEIF photos must be converted to JPEG or PNG before upload.'
  if (!['image/jpeg', 'image/png'].includes(file.type)) return 'Choose a JPEG or PNG image.'
  if (file.size > 10 * 1024 * 1024) return 'This image is larger than 10 MiB.'
  return null
}

export type Filters = { severity: string; classCode: string; status: string }
export function filterDetections(rows: Detection[], filters: Filters): Detection[] {
  return rows.filter(row => (!filters.severity || row.severity === filters.severity) &&
    (!filters.classCode || (row.reviewed_class ?? row.class_code) === filters.classCode) &&
    (!filters.status || row.review_status === filters.status))
}
