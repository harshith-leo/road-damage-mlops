// SPDX-License-Identifier: AGPL-3.0-only
import { useEffect, useRef, useState } from 'react'
import { api, type Mode, type ModelInfo, type Prediction } from './api'
import { classLabel, readPhotoGPS, severityColors, validateFile, type Coordinates } from './utils'
import { LocationMap } from './Maps'

export default function UploadPage({ info }: { info: ModelInfo | null }) {
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState('')
  const [location, setLocation] = useState<Coordinates | null>(null)
  const [locationSource, setLocationSource] = useState<'exif'|'map'|null>(null)
  const [mode, setMode] = useState<Mode>('balanced')
  const [prediction, setPrediction] = useState<Prediction | null>(null)
  const [error, setError] = useState('')
  const [loading, setLoading] = useState(false)
  const [readingGPS,setReadingGPS] = useState(false)
  const [pickMap,setPickMap] = useState(false)
  const input = useRef<HTMLInputElement>(null)
  const current = useRef(0)
  useEffect(()=> {
    if (!file) { setPreview(''); return }
    const url = URL.createObjectURL(file)
    setPreview(url)
    return ()=>URL.revokeObjectURL(url)
  },[file])
  async function choose(next: File) {
    const token = ++current.current
    setError(''); setPrediction(null); setLocation(null); setLocationSource(null); setPickMap(false)
    const message=validateFile(next)
    if (message) {setFile(null);setReadingGPS(false);setError(message);return}
    setFile(next);setReadingGPS(true)
    // Read original bytes before any preview or transformation. Send the untouched upload.
    const gps = await readPhotoGPS(next)
    if (token!==current.current) return
    setLocation(gps);setLocationSource(gps?'exif':null);setReadingGPS(false);setPickMap(false)
  }
  async function submit() {
    if (!file) return
    setLoading(true);setError('');setPrediction(null)
    try {setPrediction(await api.predict(file,mode,location))}
    catch(e){setError((e as Error).message)}
    finally {setLoading(false)}
  }
  return <section className="page"><header className="page-heading"><div><h1>Inspect a photo</h1><p>Upload a road image and review predicted damage boxes.</p></div></header>
    {info?.public_demo && <div className="demo-notice"><strong>PRIVATE UPLOAD</strong><span>Demo predictions and GPS remain in this request. They are never added to the shared map.</span></div>}
    <div className="upload-layout"><div className="upload-workspace"><div className="panel-heading"><strong>Image preview</strong>{file&&<button className="text-button" disabled={loading} onClick={()=>input.current?.click()}>Change image</button>}</div>
    <input type="file" ref={input} accept="image/jpeg,image/png,.heic,.heif" hidden onChange={e=>{const next=e.target.files?.[0];if(next)void choose(next);e.target.value=''}} />
    {!file ? <button className="drop-zone" onClick={()=>input.current?.click()} onDragOver={e=>e.preventDefault()} onDrop={e=>{e.preventDefault();const next=e.dataTransfer.files[0];if(next)void choose(next)}}><span className="upload-symbol">↥</span><strong>Choose or drop a road photo</strong><span>JPEG or PNG · up to 10 MiB{info?.public_demo ? " / 12 MP" : ""}</span><small>Convert HEIC photos to JPEG first.</small></button> : <div className="preview-wrap"><div className="image-stage"><img src={preview} alt="Uploaded road photo" />{prediction&&<svg className="box-overlay" viewBox="0 0 1000 1000" preserveAspectRatio="none" aria-label="Predicted damage boxes">{prediction.detections.map(d=>{const b=d.box_normalized;return <g key={d.id}><rect x={b.x1*1000} y={b.y1*1000} width={(b.x2-b.x1)*1000} height={(b.y2-b.y1)*1000} fill="none" stroke={severityColors[d.severity]} strokeWidth="3" vectorEffect="non-scaling-stroke"/><text x={b.x1*1000+4} y={Math.max(20,b.y1*1000-5)} fill="white" stroke="#172b36" strokeWidth="3" paintOrder="stroke" fontSize="22">{d.class_code} {Math.round(d.confidence*100)}%</text></g>})}</svg>}</div><p className="file-name">{file.name}</p></div>}
    {error&&<div className="error" role="alert">{error}</div>}
    {prediction&&<div className="result-list"><div className="panel-heading"><strong>{prediction.detections.length} detected objects</strong><span className="muted">{prediction.mode} mode</span></div>{prediction.detections.length===0?<p className="empty">No damage detected at these thresholds.</p>:prediction.detections.map(d=><div className="result-row" key={d.id}><strong>{classLabel(d.class_code)}</strong><span>{Math.round(d.confidence*100)}% confidence</span><span className={`severity ${d.severity}`}><i/>{d.severity} heuristic</span></div>)}</div>}
    </div><aside className="upload-options"><div className="panel-heading"><strong>Detection settings</strong></div><div className="option-body"><label>Operating mode</label><div className="mode-switch">{(['balanced','review'] as const).map(m=><button key={m} type="button" className={mode===m?'active':''} aria-pressed={mode===m} disabled={loading} onClick={()=>{setMode(m);setPrediction(null)}}>{m==='balanced'?'Balanced':'Review'}</button>)}</div><p className="muted">{mode==='balanced'?'Balances precision and recall.':'Recall-favouring thresholds for human review.'}</p><div className="field-divider"/><label>Photo location (optional)</label>{readingGPS?<p className="muted">Reading original EXIF metadata…</p>:location?<div className="location-readout"><strong>{locationSource==='exif'?'EXIF GPS':'Selected on map'}</strong><span>{location.latitude.toFixed(5)}, {location.longitude.toFixed(5)}</span></div>:<p className="muted">{file?'No GPS found. Choose a point on the map or continue without location.':'Choose a photo to read GPS.'}</p>}
    {file&&!readingGPS&&<><button className="text-button" onClick={()=>setPickMap(!pickMap)}>{pickMap?'Hide map':'Choose location on map'}</button>{location&&<button className="text-button" onClick={()=>{setLocation(null);setLocationSource(null);setPickMap(true)}}>Clear location</button>}{pickMap&&<LocationMap location={location} onChange={point=>{setLocation(point);setLocationSource('map')}}/>}</>}
    <button className="primary full detect-button" disabled={!file||loading||readingGPS} onClick={submit}>{loading?'Detecting…':'Detect road damage'}</button><p className="muted small">Severity is a class and box-area heuristic. Results require human verification.</p></div></aside></div>
  </section>
}
