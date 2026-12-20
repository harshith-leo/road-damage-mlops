// SPDX-License-Identifier: AGPL-3.0-only
import { useEffect, useMemo, useState } from 'react'
import { api, type DamageClass, type Detection, type ModelInfo, type ReviewUpdate } from './api'
import { classCodes, classLabel, filterDetections, severityColors, type Filters } from './utils'
import { DamageMap } from './Maps'

const empty: Filters = { severity: '', classCode: '', status: '' }

function Severity({ severity }: { severity: Detection['severity'] }) {
  return <span className={`severity ${severity}`}><i />{severity}</span>
}

export default function MapPage({ info }: { info: ModelInfo | null }) {
  const [rows, setRows] = useState<Detection[]>([])
  const [total, setTotal] = useState(0)
  const [filters, setFilters] = useState<Filters>(empty)
  const [selected, setSelected] = useState<string | null>(null)
  const [newClass, setNewClass] = useState<DamageClass>('D40')
  const [pending, setPending] = useState(false)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const filtered = useMemo(() => filterDetections(rows, filters), [rows, filters])
  const active = filtered.find(row => row.id === selected) ?? null
  const count = filtered.filter(row => row.lat != null && row.lon != null).length

  async function refresh() {
    setLoading(true); setError('')
    try { const data = await api.detections(); setRows(data.items); setTotal(data.total) }
    catch (e) { setError((e as Error).message) }
    finally { setLoading(false) }
  }
  useEffect(() => { void refresh() }, [])
  function select(id: string) {
    setSelected(id)
    const row = rows.find(item => item.id === id)
    if (row) setNewClass((row.reviewed_class ?? row.class_code) as DamageClass)
  }
  async function review(update: ReviewUpdate) {
    if (!active) return
    setPending(true); setError('')
    try {
      const changed = await api.review(active.id, update)
      setRows(previous => previous.map(row => row.id === changed.id ? changed : row))
    } catch (e) { setError((e as Error).message) }
    finally { setPending(false) }
  }
  const reviewAllowed = info?.review_writes_enabled && (!info.public_demo || active?.is_demo)
  return <section className="page">
    <header className="page-heading"><div><h1>Detection map</h1><p>Review and verify road damage detections by location.</p></div><button className="secondary" onClick={refresh} disabled={loading}>{loading ? 'Loading…' : 'Refresh'}</button></header>
    {(info?.public_demo || rows.some(row=>row.is_demo)) && <div className="demo-notice"><strong>DEMO DATA</strong><span>Fictional seed locations and detections. They do not describe actual road conditions.</span></div>}
    <div className="map-summary"><div><span>Detections shown</span><strong>{filtered.length}</strong></div><div><span>Mapped locations</span><strong>{count}</strong></div><div><span>Pending review</span><strong>{filtered.filter(row => row.review_status === 'pending').length}</strong></div><div><span>High severity (heuristic)</span><strong>{filtered.filter(row => row.severity === 'high').length}</strong></div></div>
    <div className="filters"><label>Severity<select value={filters.severity} onChange={e=>setFilters({...filters,severity:e.target.value})}><option value="">All severities</option>{['high','medium','low'].map(s=><option key={s} value={s}>{s}</option>)}</select></label><label>Damage class<select value={filters.classCode} onChange={e=>setFilters({...filters,classCode:e.target.value})}><option value="">All classes</option>{classCodes.map(c=><option key={c} value={c}>{classLabel(c)}</option>)}</select></label><label>Review status<select value={filters.status} onChange={e=>setFilters({...filters,status:e.target.value})}><option value="">All statuses</option>{['pending','confirmed','rejected','relabelled'].map(s=><option key={s} value={s}>{s}</option>)}</select></label><button className="text-button" onClick={()=>setFilters(empty)}>Clear filters</button></div>
    {error && <div className="error" role="alert">{error}</div>}
    {total > rows.length && <p className="muted">Showing the newest {rows.length} of {total} records.</p>}
    <div className="map-layout"><div className="map-panel"><div className="map-top"><strong>Road locations</strong><div className="map-legend">{(['low','medium','high'] as const).map(s=><span key={s}><i style={{background:severityColors[s]}} />{s}</span>)}</div></div><DamageMap rows={filtered} selected={active?.id ?? null} onSelect={select} /><div className="map-caption">Severity is a heuristic based on class and box area. <a href="https://www.openstreetmap.org/fixthemap" target="_blank" rel="noreferrer">Report a map issue</a></div></div>
    <aside className="list-panel"><div className="list-heading"><strong>Detections</strong><span>{filtered.length} results</span></div><div className="detection-list">{loading && !rows.length ? <p className="empty">Loading detections…</p> : !filtered.length ? <p className="empty">No detections match these filters.</p> : filtered.map(row=><button className={`detection-row ${active?.id===row.id?'selected':''}`} key={row.id} onClick={()=>select(row.id)}><div className="row-title"><strong>{classLabel(row.reviewed_class ?? row.class_code)}</strong><Severity severity={row.severity}/></div><div className="row-meta">{Math.round(row.confidence*100)}% confidence <span className="status">{row.review_status}</span></div>{row.is_demo && <span className="demo-tag">DEMO DATA</span>}{row.lat == null && <span className="muted">No location</span>}</button>)}</div>
    {active && <div className="review-panel"><div className="row-title"><h3>Review detection</h3>{active.is_demo&&<span className="demo-tag">DEMO DATA</span>}</div><p>{classLabel(active.reviewed_class ?? active.class_code)} · {active.review_status}</p><div className="review-actions"><button className="primary" disabled={!reviewAllowed||pending} onClick={()=>review({status:'confirmed'})}>Confirm</button><button className="danger" disabled={!reviewAllowed||pending} onClick={()=>review({status:'rejected'})}>Reject</button></div><label className="relabel">Change class<select value={newClass} onChange={e=>setNewClass(e.target.value as DamageClass)}>{classCodes.map(c=><option key={c} value={c}>{classLabel(c)}</option>)}</select></label><button className="secondary full" disabled={!reviewAllowed||pending} onClick={()=>review({status:'relabelled',reviewed_class:newClass})}>{pending?'Saving…':'Save class'}</button>{!reviewAllowed && <small className="muted">Reviews are unavailable for this item.</small>}</div>}</aside></div>
  </section>
}
