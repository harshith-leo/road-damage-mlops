// SPDX-License-Identifier: AGPL-3.0-only
import { useEffect, useState } from 'react'
import { api, type ModelInfo } from './api'
import MapPage from './MapPage'
import UploadPage from './UploadPage'

export default function App() {
  const [page,setPage]=useState<'map'|'upload'>(()=>location.hash==='#upload'?'upload':'map')
  const [info,setInfo]=useState<ModelInfo|null>(null)
  const [connection,setConnection]=useState<'loading'|'connected'|'offline'>('loading')
  useEffect(()=>{ api.modelInfo().then(data=>{setInfo(data);setConnection('connected')}).catch(()=>setConnection('offline')) },[])
  useEffect(()=>{const listener=()=>setPage(location.hash==='#upload'?'upload':'map');window.addEventListener('hashchange',listener);return()=>window.removeEventListener('hashchange',listener)},[])
  return <div className="app-shell"><aside className="sidebar"><a className="brand" href="#map"><span className="brand-icon"><i/><i/><i/></span><span>Road damage<br/><small>Monitoring</small></span></a><nav aria-label="Main navigation"><a className={page==='map'?'active':''} href="#map"><span>⌖</span>Detection map</a><a className={page==='upload'?'active':''} href="#upload"><span>↥</span>Inspect photo</a></nav><div className="sidebar-bottom"><a href="https://github.com/harshith-leo/road-damage-mlops" target="_blank" rel="noreferrer">Source code (AGPL-3.0)</a><div className="model-label">Model</div><strong>YOLO26n · FP32</strong><small>India target domain</small><div className={`connection ${connection}`}><i/>{connection==='connected'?'API connected':connection==='loading'?'Connecting…':'API offline'}</div>{info?.public_demo&&<div className="sandbox-label">Synthetic demo sandbox</div>}</div></aside><main className="main"><div className="topbar"><span>Road infrastructure / {page==='map'?'Review':'Detection'}</span><span className="topbar-model">{info?.model_version ?? 'Road damage detection'}</span></div>{page==='map'?<MapPage info={info}/>:<UploadPage info={info}/>}</main></div>
}
