// SPDX-License-Identifier: AGPL-3.0-only
import { describe,expect,it } from 'vitest'
import { filterDetections, readPhotoGPS, validGPS, validateFile } from './utils'
import type { Detection } from './api'

const base: Detection = { id:'a',prediction_id:'p',timestamp:'2026-12-20',model_version:'demo',lat:19,lon:72,
  review_status:'pending',reviewed_class:null,reviewed_at:null,is_demo:true,image_retained:false,class_code:'D40',
  confidence:.8,box_pixels:{x1:0,y1:0,x2:20,y2:20},box_normalized:{x1:0,y1:0,x2:.1,y2:.1},severity:'high',severity_method:'heuristic' }

describe('GPS and upload validation',()=>{
  it('keeps zero and signed coordinates and rejects malformed values',()=>{
    expect(validGPS({latitude:0,longitude:-72})).toEqual({latitude:0,longitude:-72})
    expect(validGPS({latitude:91,longitude:0})).toBeNull()
    expect(validGPS({latitude:19,longitude:NaN})).toBeNull()
    expect(validGPS(undefined)).toBeNull()
  })
  it('reads signed GPS from a synthetic JPEG before upload',async()=>{
    const bytes=Uint8Array.from(atob('/9j/4AAQSkZJRgABAQAAAQABAAD/4QCIRXhpZgAATU0AKgAAAAgAAYglAAQAAAABAAAAGgAAAAAABAABAAIAAAACTgAAAAACAAUAAAADAAAAUAADAAIAAAACVwAAAAAEAAUAAAADAAAAaAAAAAAAAAATAAAAAQAAAB4AAAABAAAAAAAAAAEAAABIAAAAAQAAAC0AAAABAAAAAAAAAAH/2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/wAARCAAIAAgDASIAAhEBAxEB/8QAHwAAAQUBAQEBAQEAAAAAAAAAAAECAwQFBgcICQoL/8QAtRAAAgEDAwIEAwUFBAQAAAF9AQIDAAQRBRIhMUEGE1FhByJxFDKBkaEII0KxwRVS0fAkM2JyggkKFhcYGRolJicoKSo0NTY3ODk6Q0RFRkdISUpTVFVWV1hZWmNkZWZnaGlqc3R1dnd4eXqDhIWGh4iJipKTlJWWl5iZmqKjpKWmp6ipqrKztLW2t7i5usLDxMXGx8jJytLT1NXW19jZ2uHi4+Tl5ufo6erx8vP09fb3+Pn6/8QAHwEAAwEBAQEBAQEBAQAAAAAAAAECAwQFBgcICQoL/8QAtREAAgECBAQDBAcFBAQAAQJ3AAECAxEEBSExBhJBUQdhcRMiMoEIFEKRobHBCSMzUvAVYnLRChYkNOEl8RcYGRomJygpKjU2Nzg5OkNERUZHSElKU1RVVldYWVpjZGVmZ2hpanN0dXZ3eHl6goOEhYaHiImKkpOUlZaXmJmaoqOkpaanqKmqsrO0tba3uLm6wsPExcbHyMnK0tPU1dbX2Nna4uPk5ebn6Onq8vP09fb3+Pn6/9oADAMBAAIRAxEAPwD5/ooooA//2Q=='),c=>c.charCodeAt(0))
    expect(await readPhotoGPS(new Blob([bytes],{type:'image/jpeg'}))).toEqual({latitude:19.5,longitude:-72.75})
  })
  it('handles missing GPS safely',async()=>{
    expect(await readPhotoGPS(new Blob(['invalid photo']))).toBeNull()
  })
  it('gives explicit HEIC and size errors',()=>{
    expect(validateFile({name:'IMG.HEIC',type:'',size:100})).toContain('HEIC')
    expect(validateFile({name:'image.jpg',type:'image/jpeg',size:11*1024*1024})).toContain('10 MiB')
    expect(validateFile({name:'image.png',type:'image/png',size:100})).toBeNull()
  })
})
describe('review filters',()=>{
  const rows=[base,{...base,id:'b',severity:'low' as const,review_status:'relabelled' as const,reviewed_class:'D20' as const}]
  it('combines severity, current class and status',()=>{
    expect(filterDetections(rows,{severity:'low',classCode:'D20',status:'relabelled'}).map(row=>row.id)).toEqual(['b'])
    expect(filterDetections(rows,{severity:'',classCode:'D40',status:''}).map(row=>row.id)).toEqual(['a'])
    expect(filterDetections(rows,{severity:'',classCode:'',status:''})).toHaveLength(2)
  })
})
