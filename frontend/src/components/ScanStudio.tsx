import { useCallback, useEffect, useRef, useState, type DragEvent, type KeyboardEvent, type PointerEvent } from 'react';
import { AlertTriangle, ArrowRight, ClipboardPaste, ImagePlus, LoaderCircle, MessageCircle, RotateCcw, ScanLine, ShieldCheck, Sparkles, Upload, X } from 'lucide-react';
import type { AdviceChatRequest, Detection, ItemSession, Material, Scan } from '../types';
import { postQuickAdvice } from '../lib/api';
import { useReveal } from '../lib/useReveal';
import { useLanguage } from '../lib/language';
import { RecommendationWizard } from './RecommendationWizard';
import { ActionCard, type ConfirmedObject } from './ActionCard';
import { imagePoint, regionFromPoints, type ImagePoint, type Region } from '../lib/region';
import { quickSamples } from '../content/quickSamples';
import { localizeMaterial, streamName } from '../content/materialLocale';
import { localizeItemName } from '../content/recommendationLocale';

const palette:Record<string,string>={
  plastic:'#d91e35',paper:'#d5a829',metal:'#389783',glass:'#629cb4',organic:'#5a9470',
  battery:'#b42318',textile:'#9878a0',e_waste:'#6d28d9',chemical_container:'#b42318',
  sharps:'#c2410c',composite_packaging:'#b45309',sanitary_waste:'#475569',
  ceramic:'#64748b',wood:'#854d0e',rubber:'#475569',cigarette_litter:'#64748b',
};
const modelName=(version:string)=>version.match(/yolo\d+[a-z]?/i)?.[0]?.toUpperCase()??'YOLO26S';
type Props={
  file:File|null;preview:string;scan:Scan|null;scanContextKey:string|null;materials:Material[];supportedIds:string[];
  busy:boolean;error:string;regionBusy:boolean;regionError:string;
  onRegion:(box:Region)=>void;onChoose:(file:File)=>void;onAnalyze:()=>void;onDemo:()=>void;
  onQuickDemo:(id:string)=>void;
  onCorrect:(d:Detection,id:string)=>void;onExclude:(id:string)=>void;onSelect:(id:string)=>void;
  selected:string|null;onManual:(id:string)=>void;active:string[];manual:string[];
  corrections:Record<string,string>;excluded:string[];
  onAskAssistant?:(request:AdviceChatRequest)=>void;
};

export function ScanStudio(p:Props){
  const {t,language}=useLanguage();
  const section=useReveal<HTMLElement>();const input=useRef<HTMLInputElement>(null);const [showBoxes,setShowBoxes]=useState(true);const[dragging,setDragging]=useState(false);
  const [drawMode,setDrawMode]=useState(false);const [draft,setDraft]=useState<{start:ImagePoint;end:ImagePoint}|null>(null);
  const [replay,setReplay]=useState(0);
  const draftRef=useRef<{start:ImagePoint;end:ImagePoint}|null>(null);
  const [drawError,setDrawError]=useState('');
  const [sessions,setSessions]=useState<Record<string,ItemSession>>({});
  const [confirmedObjects,setConfirmedObjects]=useState<Record<string,ConfirmedObject>>({});
  const [hintBusyId,setHintBusyId]=useState<string|null>(null);
  const [hintError,setHintError]=useState('');
  const [pasteHint,setPasteHint]=useState('');
  const [pasteNote,setPasteNote]=useState('');
  useEffect(()=>{setSessions({});setConfirmedObjects({});setHintBusyId(null);setHintError('');setPasteHint('');setPasteNote('');},[p.scanContextKey]);

  const applyPastedFile=useCallback((raw:File)=>{
    const ext=(raw.type.split('/')[1]||'png').replace('jpeg','jpg');
    const cleanName=!raw.name||/^image\.(png|jpe?g|webp)$/i.test(raw.name)?`clipboard-${Date.now()}.${ext}`:raw.name;
    const normalized=cleanName===raw.name?raw:new File([raw],cleanName,{type:raw.type||'image/png'});
    setPasteNote('');
    setPasteHint(t(`Đã dán ảnh từ clipboard: ${normalized.name}`,`Pasted image from clipboard: ${normalized.name}`));
    p.onChoose(normalized);
    const previewEl=document.getElementById('studio-preview');
    if(previewEl?.scrollIntoView){
      const rect=previewEl.getBoundingClientRect();
      if(rect.top<0||rect.bottom>(window.innerHeight||800)){
        previewEl.scrollIntoView({behavior:window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches?'auto':'smooth',block:'nearest'});
      }
    }
  },[p.onChoose,t]);

  useEffect(()=>{
    function onWindowPaste(event:ClipboardEvent){
      const target=event.target;
      if(target instanceof HTMLElement&&(target.tagName==='INPUT'||target.tagName==='TEXTAREA'||target.tagName==='SELECT'||target.isContentEditable)){
        return;
      }
      const data=event.clipboardData;
      if(!data)return;
      let pastedFile:File|null=null;
      if(data.items){
        for(const item of Array.from(data.items)){
          if(item.kind==='file'&&item.type.startsWith('image/')){
            pastedFile=item.getAsFile();
            if(pastedFile)break;
          }
        }
      }
      if(!pastedFile&&data.files){
        for(const f of Array.from(data.files)){
          if(f.type.startsWith('image/')){pastedFile=f;break;}
        }
      }
      if(!pastedFile)return;
      event.preventDefault();
      applyPastedFile(pastedFile);
    }
    window.addEventListener('paste',onWindowPaste);
    return ()=>window.removeEventListener('paste',onWindowPaste);
  },[applyPastedFile]);

  async function pasteFromClipboard(){
    setPasteNote('');
    if(!navigator.clipboard?.read){
      setPasteNote(t('Trình duyệt không hỗ trợ nút đọc clipboard trực tiếp — hãy nhấn Ctrl+V (hoặc Cmd+V) ở bất kỳ đâu trên trang.','Direct clipboard button is unsupported — press Ctrl+V (or Cmd+V) anywhere on the page.'));
      return;
    }
    try{
      const entries=await navigator.clipboard.read();
      const mimeTypes=['image/png','image/jpeg','image/webp'];
      for(const entry of entries){
        const matchType=mimeTypes.find(type=>entry.types.includes(type));
        if(matchType){
          const blob=await entry.getType(matchType);
          const ext=matchType.split('/')[1].replace('jpeg','jpg');
          applyPastedFile(new File([blob],`clipboard-${Date.now()}.${ext}`,{type:matchType}));
          return;
        }
      }
      setPasteNote(t('Không thấy ảnh trong clipboard. Hãy sao chép ảnh hoặc chụp màn hình rồi nhấn Ctrl+V.','No image found in clipboard. Copy an image or screenshot first, then press Ctrl+V.'));
    }catch{
      setPasteNote(t('Trình duyệt chưa cấp quyền đọc clipboard qua nút bấm — bạn cứ nhấn trực tiếp Ctrl+V (hoặc Cmd+V) để dán ảnh.','Clipboard read permission denied — press Ctrl+V (or Cmd+V) directly to paste your image.'));
    }
  }
  const emptySession:ItemSession={confirmedObjectId:'',answers:{},recommendation:null};
  const sessionKey=p.selected&&p.selected!=='manual'&&p.scanContextKey?`${p.scanContextKey}:${p.selected}`:p.scanContextKey?`${p.scanContextKey}:manual`:'manual';
  const session=sessions[sessionKey]??emptySession;
  const updateSession=(next:ItemSession)=>setSessions(previous=>({...previous,[sessionKey]:next}));
  const clearSession=(id:string)=>{if(p.scanContextKey)setSessions(previous=>({...previous,[`${p.scanContextKey}:${id}`]:emptySession}));};
  const clearConfirmed=(id:string)=>setConfirmedObjects(previous=>{if(!(id in previous))return previous;const next={...previous};delete next[id];return next;});
  async function applyCrossClassHint(d:Detection){
    const hint=d.cross_class_hint;
    if(!hint||hintBusyId)return;
    setHintBusyId(d.id);
    setHintError('');
    try{
      const updated=await postQuickAdvice({
        object_id:hint.object_id,
        category_id:hint.category_id,
        answers:{},
        match_status:'matched',
        source:'corrected',
        detected_category_id:d.yolo_category_id??d.category_id??undefined,
      });
      setConfirmedObjects(previous=>({
        ...previous,
        [d.id]:{objectId:hint.object_id,nameVi:hint.name_vi,categoryId:hint.category_id,card:updated,source:'hint'},
      }));
      if(p.scanContextKey){
        setSessions(previous=>({...previous,[`${p.scanContextKey}:${d.id}`]:{confirmedObjectId:hint.object_id,answers:{},recommendation:null}}));
      }
      p.onCorrect(d,hint.category_id);
    }catch(err){
      setHintError(err instanceof Error?err.message:t('Không áp dụng được gợi ý.','Could not apply the suggestion.'));
    }finally{
      setHintBusyId(null);
    }
  }
  function handleActionCardConfirm(d:Detection,payload:ConfirmedObject){
    setConfirmedObjects(previous=>({...previous,[d.id]:payload}));
    if(p.scanContextKey){
      setSessions(previous=>({...previous,[`${p.scanContextKey}:${d.id}`]:{confirmedObjectId:payload.objectId,answers:{},recommendation:null}}));
    }
    const currentCat=p.corrections[d.id]??d.category_id??'';
    if(payload.categoryId&&payload.categoryId!==currentCat){
      p.onCorrect(d,payload.categoryId);
    }
  }
  const material=(id:string)=>{const entry=p.materials.find(m=>m.id===id);return entry?localizeMaterial(entry,language):undefined;};
  const detectionTitle=(d:Detection,categoryId:string,confirmed?:ConfirmedObject)=>{
    if(confirmed)return localizeItemName(confirmed.objectId,confirmed.nameVi,language);
    if(p.corrections[d.id])return material(categoryId)?.name??categoryId;
    if(d.match_status==='unknown_object'){
      return language==='en'
        ?`Unidentified (${material(categoryId)?.name??'unknown'})`
        :(d.item_name_vi||`Chưa xác định (nghi ${material(categoryId)?.name??d.label})`);
    }
    if(d.kb_object_id)return localizeItemName(d.kb_object_id,d.item_name_vi||d.label,language);
    return material(categoryId)?.name??(language==='en'?'Detected item':(d.item_name_vi||d.label));
  };
  function drop(e:DragEvent){e.preventDefault();setDragging(false);const f=e.dataTransfer.files[0];if(f){setPasteHint('');setPasteNote('');p.onChoose(f);}}
  function boxKey(e:KeyboardEvent<SVGGElement>,id:string){if(e.key==='Enter'||e.key===' '){e.preventDefault();p.onSelect(id);}}
  function point(e:PointerEvent<SVGSVGElement>,clamp=false){return p.scan?imagePoint(e.clientX,e.clientY,e.currentTarget.getBoundingClientRect(),p.scan.image_width,p.scan.image_height,clamp):null;}
  function pointerDown(e:PointerEvent<SVGSVGElement>){if(!drawMode||p.regionBusy)return;const start=point(e);if(!start)return;e.preventDefault();e.currentTarget.setPointerCapture?.(e.pointerId);draftRef.current={start,end:start};setDraft(draftRef.current);setDrawError('');}
  function pointerMove(e:PointerEvent<SVGSVGElement>){if(!draftRef.current)return;const end=point(e,true);if(!end)return;draftRef.current={...draftRef.current,end};setDraft(draftRef.current);}
  function pointerUp(e:PointerEvent<SVGSVGElement>){if(!draftRef.current)return;const end=point(e,true)??draftRef.current.end;const box=regionFromPoints(draftRef.current.start,end);draftRef.current=null;setDraft(null);e.currentTarget.releasePointerCapture?.(e.pointerId);if(box[2]-box[0]<16||box[3]-box[1]<16){setDrawError('Vùng khoanh quá nhỏ; hãy kéo rộng ít nhất 16 pixel mỗi chiều.');return;}setDrawMode(false);p.onRegion(box);}
  const presentDetections=p.scan?.detections.filter(d=>!p.excluded.includes(d.id))??[];
  const cinematic=!!p.scan&&!!p.preview&&presentDetections.length>0&&!drawMode&&showBoxes;
  const cinematicKey=`${p.scanContextKey??p.file?.name??'scan'}-${replay}`;
  const selectedDetection=presentDetections.find(d=>d.id===p.selected)??null;
  const selectedCategory=selectedDetection?(p.corrections[selectedDetection.id]??selectedDetection.category_id??''):p.manual.at(-1)??'';
  const detectedCategoryId=selectedDetection?.category_id??'';
  const selectedCorrection=selectedDetection?p.corrections[selectedDetection.id]:undefined;
  const recommendationSource=selectedDetection?.category_id?(selectedCorrection!==undefined&&selectedCorrection!==selectedDetection.category_id?'corrected':'detected'):'manual';
  const warnings=(p.scan?.warnings??[]).map(w=>p.scan?.mode==='demo'&&/minh họa/i.test(w)?'Ảnh mẫu trình diễn quy trình nhận diện với các khung vật thể minh họa.':w);

  const basketPrompt=presentDetections.length>0
    ?language==='en'
      ?`I scanned ${presentDetections.length} items: ${presentDetections.map((d,idx)=>{const confirmed=confirmedObjects[d.id];const activeCard=confirmed?.card??d.quick_card;const itemLabel=confirmed?localizeItemName(confirmed.objectId,confirmed.nameVi,language):(material(p.corrections[d.id]??d.category_id??'')?.name||'unclassified item');const streamLabel=activeCard?streamName(activeCard.stream_id,language,activeCard.bin_label):'unclassified';return `#${idx+1} ${itemLabel} (${streamLabel})`;}).join('; ')}. Please suggest a practical and safe order for handling this batch.`
      :`Mình vừa quét ảnh gồm ${presentDetections.length} món: ${presentDetections.map((d,idx)=>{const confirmed=confirmedObjects[d.id];const activeCard=confirmed?.card??d.quick_card;return `#${idx+1} ${confirmed?confirmed.nameVi:(d.item_name_vi||material(p.corrections[d.id]??d.category_id??'')?.name||d.label)} (${activeCard?.bin_label||d.category_id||'chưa rõ'})`;}).join('; ')}. Hãy hướng dẫn mình thứ tự xử lý gọn và an toàn cho khay rác này.`
    :'';

  return <section ref={section} className="section" id="studio" aria-labelledby="studio-title"><div className="wrap">
    <div className="section-head reveal"><div><div className="section-n">02 / INTERACTIVE SCAN EXPERIENCE · 2-STAGE CLIP</div><h2 className="section-title" id="studio-title">SCAN STUDIO</h2></div><p className="section-sub">{t('Tải ảnh để chạy YOLO khoanh vùng → CLIP nhận diện đồ vật cụ thể → Thẻ hành động ngay lập tức.','Upload an image for YOLO detection → CLIP object identification → Instant action guidance.')}</p></div>
    <div className="quick-samples reveal" aria-label={t('Ba tình huống thử nhanh','Three quick demo scenarios')}>
      <div className="quick-samples-intro"><span className="section-n">{t('THỬ NHANH / 03 TÌNH HUỐNG','QUICK TRY / 03 SCENARIOS')}</span><p>{t('Chọn một ảnh để xem AI 2 tầng nhận diện từng vật thể và tự động đưa hướng dẫn.','Choose a photo to see 2-stage AI detect each object and show instant guidance.')}</p></div>
      <div className="quick-samples-grid">{quickSamples.map((sample,i)=><button className="quick-sample" type="button" key={sample.id} disabled={p.busy||p.regionBusy} aria-pressed={p.file?.name===sample.fileName} onClick={()=>p.onQuickDemo(sample.id)}>
        <span className="quick-sample-image"><img src={sample.image} alt="" loading="lazy"/><span>{String(i+1).padStart(2,'0')}</span></span>
        <span className="quick-sample-copy"><b>{t(sample.titleVi,sample.titleEn)}</b><small>{t(sample.detailVi,sample.detailEn)}</small><em>{t('Chạy qua API ↗','Run through API ↗')}</em></span>
      </button>)}</div>
      <p className="quick-samples-credit">{t('Ảnh mẫu từ tập huấn luyện của dự án; kết quả hiển thị là dự đoán mới của API, không phải số liệu đánh giá. Nguồn ảnh:','Sample photos are from the project training set; displayed results are fresh API predictions, not evaluation metrics. Image source:')} <a href="https://universe.roboflow.com/material-identification/garbage-classification-3/dataset/2" target="_blank" rel="noreferrer">Garbage Classification 3 v2</a> · <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noreferrer">CC BY 4.0</a>.</p>
    </div>
    <div className="scan-panel reveal" id="scan-panel">
      <input ref={input} type="file" accept="image/jpeg,image/png,image/webp" capture="environment" hidden onChange={e=>{if(e.target.files?.[0]){setPasteHint('');setPasteNote('');p.onChoose(e.target.files[0]);}e.currentTarget.value='';}}/>
      <div className="upload-column">
      <button className={`upload-box${dragging?' drag':''}`} type="button" onClick={()=>input.current?.click()} onDragOver={e=>{e.preventDefault();setDragging(true);}} onDragLeave={()=>setDragging(false)} onDrop={drop} aria-label={t('Kéo thả ảnh, dán Ctrl+V hoặc chọn ảnh để phân loại','Drop, paste Ctrl+V, or choose an image to classify')}>
        <span className="upload-icon"><ImagePlus size={47} strokeWidth={1.2}/></span><span className="upload-heading">{t('Đưa ảnh vào hệ thống','Add an image')}</span><span className="upload-help">{t('Kéo thả, dán ảnh (Ctrl+V)','Drag, paste (Ctrl+V)')}<br/>{t('hoặc chọn từ thiết bị của bạn.','or choose it from your device.')}</span><span className="choose"><Upload size={15}/> &nbsp; {t('Chọn ảnh từ thiết bị','Choose an image')}</span><span className="upload-note">JPG, PNG, WebP · {t('tối đa','up to')} 10 MB<br/>{t('Xử lý hoàn toàn local qua YOLO + CLIP.','Processed locally via YOLO + CLIP.')}</span>
      </button>
      <button className="paste-btn" type="button" onClick={pasteFromClipboard} disabled={p.busy}><ClipboardPaste size={14}/> {t('Dán ảnh (Ctrl+V)','Paste image (Ctrl+V)')}</button>
      {pasteHint&&<p className="paste-note is-ok" role="status">{pasteHint}</p>}
      {pasteNote&&<p className="paste-note" role="status">{pasteNote}</p>}
      </div>
      <div className={`preview${p.busy?' is-scanning':''}${p.preview?' has-image':''}${p.scan?' has-result':''}${cinematic?' is-cinematic':''}`} id="studio-preview">
        {p.preview?<img key={`photo-${cinematicKey}`} src={p.preview} alt={`${t('Ảnh cần phân loại','Image to classify')}: ${p.file?.name??t('ảnh đã chọn','selected image')}`}/>:<div className="preview-placeholder"><ImagePlus size={29}/><strong>{t('Ảnh sẽ xuất hiện tại đây','Your image will appear here')}</strong><span>{t('CHỜ ẢNH ĐẦU VÀO','WAITING FOR IMAGE')}</span></div>}
        {cinematic&&<div className="cinematic-lock" key={`lock-${cinematicKey}`} aria-hidden="true"><span className="cinematic-reticle"/><span className="cinematic-sweep"/><span className="cinematic-readout">SOICTERRA / 2-STAGE LOCK</span></div>}
        {p.scan&&p.preview&&(showBoxes||drawMode)&&<svg key={`boxes-${cinematicKey}`} className={`box-overlay${drawMode?' draw-mode':''}`} viewBox={`0 0 ${p.scan.image_width} ${p.scan.image_height}`} preserveAspectRatio="xMidYMid meet" role="img" aria-label={drawMode?t('Kéo để khoanh vùng vật thể bị bỏ sót','Drag to mark a missed object'):t(`${presentDetections.length} bounding box từ API`,`${presentDetections.length} bounding box${presentDetections.length===1?'':'es'} from API`)} onPointerDown={pointerDown} onPointerMove={pointerMove} onPointerUp={pointerUp} onPointerCancel={()=>{draftRef.current=null;setDraft(null);}}>
          {drawMode&&<rect className="draw-hit-area" x="0" y="0" width={p.scan.image_width} height={p.scan.image_height} fill="transparent"/>}
          {showBoxes&&presentDetections.map((d,i)=>{const confirmed=confirmedObjects[d.id];const category=p.corrections[d.id]??d.category_id??'';const[x1,y1,x2,y2]=d.bbox_xyxy;const rawTitle=detectionTitle(d,category,confirmed);const titleText=rawTitle.length>26?`${rawTitle.slice(0,25)}…`:rawTitle;return <g className="detected-box" style={{animationDelay:cinematic?`${620+Math.min(i,6)*170}ms`:`${Math.min(i,6)*110}ms`}} key={d.id} onClick={()=>!drawMode&&p.onSelect(d.id)} onKeyDown={e=>!drawMode&&boxKey(e,d.id)} tabIndex={drawMode?-1:0} role="button" aria-pressed={p.selected===d.id} aria-label={t(`${material(category)?.name??d.label}, vật thể ${i+1}`,`${material(category)?.name??'Detected item'}, item ${i+1}`)}>
            <rect x={x1} y={y1} width={x2-x1} height={y2-y1} fill="none" stroke={p.selected===d.id?'#ffffff':palette[category]??'#cb1028'} strokeWidth={p.selected===d.id?4:Math.max(2,p.scan!.image_width/420)}/>
            <text x={x1+5} y={Math.max(20,y1-6)} fill={palette[category]??'#cb1028'} fontFamily="Arial,sans-serif" fontWeight="700" fontSize={Math.max(14,p.scan!.image_width/48)}>{String(i+1).padStart(2,'0')} · {titleText}{p.scan!.mode==='real'&&d.confidence!=null?` ${Math.round(d.confidence*100)}%`:''}</text>
          </g>;})}
          {draft&&<rect className="draft-region" x={Math.min(draft.start.x,draft.end.x)} y={Math.min(draft.start.y,draft.end.y)} width={Math.abs(draft.end.x-draft.start.x)} height={Math.abs(draft.end.y-draft.start.y)}/>}
        </svg>}
        {p.busy&&<span className="scan-beam" aria-hidden="true"/>}
        {(p.busy||p.scan)&&<div className={`preview-state${p.scan?' is-complete':''}${cinematic?' cinematic-count':''}`} key={`count-${cinematicKey}`} aria-hidden="true"><span className="preview-state-dot"/><span>{p.busy?t('ĐANG PHÂN TÍCH 2 TẦNG','ANALYZING 2 STAGES'):p.scan?.mode==='demo'?t(`${String(presentDetections.length).padStart(2,'0')} KHUNG MINH HỌA`,`${String(presentDetections.length).padStart(2,'0')} ILLUSTRATIVE BOXES`):presentDetections.length?t(`${String(presentDetections.length).padStart(2,'0')} VẬT THỂ ĐƯỢC PHÁT HIỆN`,`${String(presentDetections.length).padStart(2,'0')} OBJECTS DETECTED`):t('HOÀN TẤT · CHƯA CÓ PHÁT HIỆN','COMPLETE · NO DETECTIONS')}</span></div>}
        <span className="corner tl" aria-hidden="true"/><span className="corner br" aria-hidden="true"/>
        <div className="preview-top"><span className="tiny-pill" id="photo-label">{p.file?p.file.name.slice(0,38):'PHOTO INPUT'}</span><span className={`tiny-pill demo-pill`}>{p.scan?.mode==='real'?(p.scan.stage2_enabled?'AI · YOLO + CLIP':'AI · LIVE'):p.scan?.mode==='demo'?'ẢNH MẪU · DEMO':p.file?'READY':'WAITING'}</span></div>
        <div className="preview-bottom"><span>{p.scan?`${p.scan.detections.length} detections · ${p.scan.image_width} × ${p.scan.image_height}${p.scan.inference_ms?` · ${p.scan.inference_ms} ms`:''}`:p.file?`${(p.file.size/1024/1024).toFixed(2)} MB · preview`:'YOLO bbox · CLIP item · Action Card'}</span><span>⌗ &nbsp; SOICTERRA</span></div>
      </div>
      <div className="results" aria-live="polite">
        <h3 className="results-title">{p.busy?t('ĐANG PHÂN TÍCH…','ANALYZING…'):p.scan?t(`KẾT QUẢ (${presentDetections.length})`,`RESULTS (${presentDetections.length})`):t('KẾT QUẢ PHÂN TÍCH','ANALYSIS RESULTS')}</h3>
        {p.scan?<>
          <div className="result-meta"><span className={`badge ${p.scan.mode==='demo'?'demo':''}`}>{p.scan.mode==='demo'?t('DEMO · ẢNH MẪU','DEMO · SAMPLE IMAGE'):t('AI · KẾT QUẢ MÔ HÌNH','AI · MODEL RESULTS')}</span>{p.scan.mode==='demo'?<span className="badge">{t('TRÌNH DIỄN API','API DEMO')}</span>:p.scan.model_version&&<span className="badge">{modelName(p.scan.model_version)}</span>}{p.scan.stage2_enabled&&<span className="badge">CLIP STAGE 2</span>}</div>
          <div className="results-note">Taxonomy {p.scan.taxonomy_version} · {p.scan.stage2_enabled?`Stage 1: ${p.scan.stage1_ms ?? '—'} ms · Stage 2 CLIP (Unknown-Gated): ${p.scan.stage2_ms ?? '—'} ms`:t(`${p.scan.supported_category_ids.length} lớp YOLO`,`${p.scan.supported_category_ids.length} YOLO classes`)}{p.scan.filtered_non_waste?t(` · Đã lọc ${p.scan.filtered_non_waste} khung nhiễu`,` · Filtered ${p.scan.filtered_non_waste} non-waste boxes`):''}.</div>
          {warnings.map((w,i)=><p className="result-warning" role="status" key={i}>{w}</p>)}
          <button className="choose region-action" type="button" aria-pressed={drawMode} disabled={p.regionBusy} onClick={()=>{setDrawMode(value=>!value);setDraft(null);draftRef.current=null;setDrawError('');}}>{p.regionBusy?t('Đang nhận diện lại vùng…','Re-analyzing region…'):drawMode?t('Hủy khoanh vùng','Cancel region'):t('Khoanh vật thể bị bỏ sót','Mark a missed object')}</button>
          {drawMode&&<p className="results-note" role="status">{t('Kéo trực tiếp trên ảnh để chọn một vùng hình chữ nhật. YOLO + CLIP sẽ nhận diện riêng vùng này.','Drag on the image to select a rectangular region. YOLO + CLIP will analyze that region separately.')}</p>}
          {(drawError||p.regionError)&&<p className="result-warning" role="alert">{drawError||p.regionError} {t('Bạn vẫn có thể tra cứu KB thủ công.','You can still browse the knowledge base manually.')}</p>}
          {p.scan.mode==='real'&&!p.scan.detections.length&&<p className="result-warning">{t('Không có phát hiện thuộc lớp mô hình đang hỗ trợ. Hãy khoanh vùng vật thể hoặc tra cứu KB bên dưới.','No objects matched the model’s supported classes. Draw a region or browse the knowledge base below.')}</p>}
          {hintError&&<p className="result-warning" role="alert"><AlertTriangle size={14}/> {hintError}</p>}
          <div className="result-list" aria-label={t('Danh sách vật thể được trả về từ API','Objects returned by the API')}>{presentDetections.map((d,i)=>{const confirmed=confirmedObjects[d.id];const activeCard=confirmed?.card??d.quick_card;const id=p.corrections[d.id]??d.category_id??'';const displayTitle=detectionTitle(d,id,confirmed);const yoloName=material(d.yolo_category_id??d.category_id??'')?.name??d.label;const hint=d.cross_class_hint;return <article className={`result-card${p.selected===d.id?' selected':''}`} style={{animationDelay:`${Math.min(i,6)*110}ms`}} key={d.id}>
            <button className="result-select" aria-pressed={p.selected===d.id} aria-label={t(`Chọn vật thể ${i+1}: ${material(id)?.name??d.label}`,`Select item ${i+1}: ${material(id)?.name??'Detected item'}`)} onClick={()=>p.onSelect(d.id)}><span className="result-icon" style={{color:palette[id]??'#cb1028'}}>{String(i+1).padStart(2,'0')}</span><span className="result-text"><b>{displayTitle}</b><small className={confirmed?'result-trace-confirmed':undefined}>{confirmed?t(`${confirmed.source==='hint'?'Đã xác nhận gợi ý CLIP':'Đã chọn món KB'} · YOLO gợi ý: ${yoloName}`,`${confirmed.source==='hint'?'Confirmed CLIP hint':'Selected KB item'} · YOLO suggested: ${yoloName}`):p.corrections[d.id]?t(`Đã sửa nhãn · YOLO gợi ý: ${material(d.yolo_category_id ?? '')?.name ?? d.label}`,`Label corrected · YOLO suggested: ${material(d.yolo_category_id ?? '')?.name ?? d.label}`):d.stage2_override&&d.override_note_vi?(language==='en'?'Model override applied':d.override_note_vi):d.origin==='manual'?t('Vùng khoanh · chưa nhận diện','Marked region · not identified'):d.origin==='illustration'?t('Phát hiện minh họa','Illustrative detection'):d.match_status==='matched'?t(`Nhóm ${material(id)?.name??id} · CLIP chi tiết hóa`,`${material(id)?.name??id} group · refined by CLIP`):d.match_status==='unknown_object'?t(`Chưa xác định rõ (nghi nhóm ${material(id)?.name??id})`,`Unidentified (possibly ${material(id)?.name??id})`):t('Nhãn YOLO','YOLO label')}</small>{activeCard&&(confirmed||!p.corrections[d.id])&&<small style={{color:activeCard.bin_color,fontWeight:700}}>{streamName(activeCard.stream_id,language,activeCard.bin_label)}</small>}{sessions[`${p.scanContextKey}:${d.id}`]?.recommendation?.status==='complete'&&<small>{t('Đã có hướng dẫn chi tiết','Detailed guidance is ready')}</small>}</span><span className="score" title={t('Độ tin cậy mô hình YOLO','YOLO model confidence')}>{p.scan!.mode==='real'&&d.confidence!=null?`${Math.round(d.confidence*100)}%`:'—'}</span></button>
            {hint&&!confirmed&&!p.corrections[d.id]&&<button type="button" className={`result-hint-btn${hint.is_hazardous?' is-hazard':''}`} disabled={hintBusyId!==null} onClick={()=>void applyCrossClassHint(d)}><span className="result-hint-copy">{hint.is_hazardous?<AlertTriangle size={14}/>:<Sparkles size={14}/>}<span>{hint.is_hazardous?t('Cảnh báo ngoài nhóm:','Hazard outside group:'):t('Gợi ý CLIP:','CLIP suggestion:')} <strong>{t('Đổi sang ','Switch to ')}{localizeItemName(hint.object_id,hint.name_vi,language)}</strong></span></span>{hintBusyId===d.id?<LoaderCircle size={14} className="spin"/>:<ArrowRight size={14}/>}</button>}
            <div className="result-actions"><label className="sr-only" htmlFor={`correction-${d.id}`}>{t(`Sửa nhãn vật thể ${i+1}`,`Edit label for item ${i+1}`)}</label><select id={`correction-${d.id}`} value={id} onChange={e=>{clearConfirmed(d.id);clearSession(d.id);p.onCorrect(d,e.target.value);}}><option value="">{t('Chưa xác định','Unclassified')}</option>{p.materials.map(m=><option key={m.id} value={m.id}>{localizeMaterial(m,language).name}{p.supportedIds.includes(m.id)?'':t(' · tra cứu tay',' · manual lookup')}</option>)}</select><button title={t('Loại bỏ vật thể này','Remove this item')} aria-label={t(`Loại bỏ vật thể ${i+1}`,`Remove item ${i+1}`)} onClick={()=>{clearConfirmed(d.id);clearSession(d.id);p.onExclude(d.id);}}><X size={15}/></button></div>
          </article>;})}</div>
          {!presentDetections.length&&<div className="result-empty">{t('Không có vật thể đang chọn. Tra cứu toàn bộ thư viện bên dưới.','No items selected. Browse the full library below.')}</div>}
          <button className="choose guidance-jump" type="button" aria-controls="studio-guidance" onClick={()=>document.getElementById('studio-guidance')?.scrollIntoView({behavior:'smooth',block:'start'})}>{selectedDetection?.quick_card?t('Xem Thẻ hành động ngay','View the Action Card now'):t('Chọn đồ vật để xem lời khuyên','Select an item for guidance')} <ArrowRight size={15}/></button>
          <div className="result-count">{t(`${p.active.length} nhóm vật liệu đang được xem xét`,`${p.active.length} material group${p.active.length===1?'':'s'} in review`)}</div>
          {p.scan.summary.length>0&&<div className="results-note" aria-live="polite">{t('Tóm tắt đang chọn: ','Current selection: ')}{p.scan.summary.map(row=>`${language==='en'?material(row.category_id)?.name??row.name:row.name} × ${row.estimated_count}`).join(' · ')}</div>}
        </>:<>
          <div className="results-note">{t('Kết quả gồm khung YOLO, định danh đồ vật CLIP và Thẻ hành động ngay lập tức.','Results include YOLO boxes, CLIP item identification, and an instant Action Card.')}</div>
          <div className="result-empty">{p.busy?t('Đang chờ phản hồi FastAPI (YOLO + CLIP). Bạn vẫn có thể tra cứu KB.','Waiting for FastAPI (YOLO + CLIP). You can still browse the knowledge base.'):t('Chọn ảnh để bắt đầu hoặc tra cứu KB thủ công.','Choose an image to start or browse the knowledge base manually.')}</div>
          <button className="textbtn" type="button" onClick={()=>p.onSelect('manual')}>{t('Tra cứu toàn bộ KB','Browse the full knowledge base')}</button>
          {p.selected==='manual'&&<button className="choose guidance-jump" type="button" aria-controls="studio-guidance" onClick={()=>document.getElementById('studio-guidance')?.scrollIntoView({behavior:'smooth',block:'start'})}>{t('Mở tra cứu KB','Open knowledge base')} <ArrowRight size={15}/></button>}
        </>}
        {p.error&&<div className="feedback error-feedback" role="alert"><b>{t('KHÔNG THỂ PHÂN TÍCH','ANALYSIS FAILED')}</b><br/>{p.error}</div>}
        <button className="choose" disabled={!p.file||p.busy} onClick={p.onAnalyze}>{p.busy?<><LoaderCircle size={15} className="spin"/> {t('Đang gửi ảnh…','Uploading image…')}</>:<><ScanLine size={15}/> {t('Phân tích ảnh','Analyze image')} <ArrowRight size={15}/></>}</button>
        {p.scan&&<div className="studio-tools-inline">{presentDetections.length>0&&<button className="textbtn" onClick={()=>{setShowBoxes(true);setDrawMode(false);setReplay(value=>value+1);document.getElementById('studio-preview')?.scrollIntoView?.({behavior:window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches?'auto':'smooth',block:'start'});}}><ScanLine size={13}/>{t('Xem lại màn quét','Replay the scan')}</button>}<button className="textbtn" onClick={()=>setShowBoxes(v=>!v)}>{showBoxes?t('Ẩn khung nhận diện','Hide detection boxes'):t('Hiện khung nhận diện','Show detection boxes')}</button><button className="textbtn" onClick={()=>input.current?.click()}><RotateCcw size={13}/> {t('Đổi ảnh','Change image')}</button></div>}
      </div>
    </div>
    {(p.scan||p.selected==='manual')&&<div className="studio-guidance" id="studio-guidance">
      <div className="studio-guidance-intro"><span className="section-n">{t('HƯỚNG XỬ LÝ · STAGE 2 + KB','HANDLING GUIDANCE · STAGE 2 + KB')}</span><h3>{t('THẺ HÀNH ĐỘNG & LỜI KHUYÊN TỪNG ĐỒ VẬT','ACTION CARDS & ITEM-BY-ITEM GUIDANCE')}</h3><p>{t('YOLO gợi ý nhóm vật liệu → CLIP nhận diện món đồ và chỉ sửa nhóm khi vượt qua 5 điều kiện kiểm tra để mở ngay Thẻ hành động. Bạn có thể bấm chip để chỉnh tình trạng hoặc tra cứu toàn bộ KB bên dưới.','YOLO suggests a material group. CLIP identifies the item and can correct the group if all five checks pass. Use the chips to update its condition, or browse the full knowledge base below.')}</p></div>
      {presentDetections.length>0&&<div className="session-basket-bar">
        <div className="session-basket-chips">
          <strong>{t(`Khay phiên quét (${presentDetections.length}):`,`Scan session (${presentDetections.length}):`)}</strong>
          {presentDetections.map((d,i)=>{const confirmed=confirmedObjects[d.id];const activeCard=confirmed?.card??d.quick_card;const id=p.corrections[d.id]??d.category_id??'';return <button type="button" key={d.id} className="session-basket-chip" style={{borderLeftColor:activeCard?.bin_color??palette[d.category_id??'']??'#94a3b8'}} onClick={()=>p.onSelect(d.id)}>#{i+1} {detectionTitle(d,id,confirmed)} · {activeCard?streamName(activeCard.stream_id,language,activeCard.bin_label):language==='en'?'Collection':d.category_id}</button>;})}
        </div>
        {p.onAskAssistant&&<button type="button" className="action-chat-btn" onClick={()=>p.onAskAssistant?.({prompt:basketPrompt})}><MessageCircle size={14}/> {t('Hỏi Trợ lý xử lý khay này','Ask the assistant about this batch')}</button>}
      </div>}
      {selectedDetection&&<ActionCard detection={selectedDetection} selectedCategory={selectedCategory} correctionCategory={selectedCorrection} confirmedCard={confirmedObjects[selectedDetection.id]?.card??null} confirmedMeta={confirmedObjects[selectedDetection.id]?{objectId:confirmedObjects[selectedDetection.id].objectId,nameVi:confirmedObjects[selectedDetection.id].nameVi,categoryId:confirmedObjects[selectedDetection.id].categoryId,source:confirmedObjects[selectedDetection.id].source}:null} onConfirmObject={(payload)=>handleActionCardConfirm(selectedDetection,payload)} onAskAssistant={p.onAskAssistant} onSelectObjectId={(objId)=>updateSession({confirmedObjectId:objId,answers:{},recommendation:null})}/>}
      {selectedDetection&&<p className="result-warning">{t(`Vật thể ${String(p.scan!.detections.findIndex(d=>d.id===selectedDetection.id)+1).padStart(2,'0')} · YOLO gợi ý: ${material(selectedDetection.yolo_category_id??selectedDetection.category_id??'')?.name??selectedDetection.label} (${selectedDetection.yolo_category_id??selectedDetection.category_id??'chưa xác định'})${selectedDetection.stage2_override ? ` → CLIP tự sửa sang: ${selectedDetection.label} (${selectedDetection.category_id})` : ''}${confirmedObjects[selectedDetection.id] ? ` → ${confirmedObjects[selectedDetection.id].source==='hint'?'Xác nhận gợi ý CLIP':'Chọn nhanh KB'}: ${confirmedObjects[selectedDetection.id].nameVi} (${confirmedObjects[selectedDetection.id].categoryId})` : ''}. Nhóm đang chọn: ${material(selectedCategory)?.name??(selectedCategory||'chưa xác định')}.`,`Item ${String(p.scan!.detections.findIndex(d=>d.id===selectedDetection.id)+1).padStart(2,'0')} · YOLO suggestion: ${material(selectedDetection.yolo_category_id??selectedDetection.category_id??'')?.name??selectedDetection.label} (${selectedDetection.yolo_category_id??selectedDetection.category_id??'unclassified'})${selectedDetection.stage2_override ? ` → CLIP corrected to: ${material(selectedDetection.category_id??'')?.name??selectedDetection.category_id}` : ''}${confirmedObjects[selectedDetection.id] ? ` → ${confirmedObjects[selectedDetection.id].source==='hint'?'Confirmed CLIP hint':'Selected KB item'}: ${localizeItemName(confirmedObjects[selectedDetection.id].objectId,confirmedObjects[selectedDetection.id].nameVi,language)} (${material(confirmedObjects[selectedDetection.id].categoryId)?.name??confirmedObjects[selectedDetection.id].categoryId})` : ''}. Selected group: ${material(selectedCategory)?.name??(selectedCategory||'unclassified')}.`)}</p>}
      <details className="manual-kb-drawer" open={p.selected==='manual'||!selectedDetection?.quick_card}>
        <summary>{t('Tra cứu thủ công & điền bảng câu hỏi đầy đủ (201 đồ vật trong KB)','Manual lookup & full questionnaire (201 KB items)')}</summary>
        <RecommendationWizard key={`${sessionKey}:${selectedCategory}`} categoryId={selectedCategory} detectedCategoryId={detectedCategoryId} source={recommendationSource} session={session} onSessionChange={updateSession}/>
      </details>
    </div>}
    <div className="studio-tools"><span className="tiny"><ShieldCheck size={13}/> {t('YOLO26s + Local CLIP + KB 201 đồ vật đồng bộ từ FastAPI (100% local).','YOLO26s + Local CLIP + 201-item KB synchronized from FastAPI (100% local).')}</span><button className="textbtn" onClick={p.onDemo} disabled={p.busy||p.regionBusy}><ScanLine size={13}/> {t('Chạy ảnh mẫu qua API','Run sample image via API')}</button></div>
  </div></section>;
}
