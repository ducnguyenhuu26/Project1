import { useCallback, useEffect, useRef, useState, type DragEvent, type KeyboardEvent, type PointerEvent } from 'react';
import { ArrowRight, Camera, ClipboardPaste, ImagePlus, LoaderCircle, MessageCircle, RotateCcw, ScanLine, ShieldCheck, Upload, X } from 'lucide-react';
import type { AdviceChatRequest, Detection, ItemSession, Material, Scan } from '../types';
import { useReveal } from '../lib/useReveal';
import { useLanguage } from '../lib/language';
import { RecommendationWizard } from './RecommendationWizard';
import { ActionCard } from './ActionCard';
import { imagePoint, regionFromPoints, type ImagePoint, type Region } from '../lib/region';
import { quickSamples } from '../content/quickSamples';
import { localizeMaterial, streamName } from '../content/materialLocale';

const palette:Record<string,string>={
  plastic:'#d91e35',paper:'#d5a829',metal:'#389783',glass:'#629cb4',organic:'#5a9470',
  battery:'#b42318',textile:'#9878a0',e_waste:'#6d28d9',chemical_container:'#b42318',
  sharps:'#c2410c',composite_packaging:'#b45309',sanitary_waste:'#475569',
  ceramic:'#64748b',wood:'#854d0e',rubber:'#475569',cigarette_litter:'#64748b',
};
const modelName=(version:string)=>version.match(/yolo\d+[a-z]?/i)?.[0]?.toUpperCase()??'YOLO26S';
const noDetectionWarningVi='Không phát hiện được vật thể không có nghĩa là ảnh không chứa vật liệu đó, xin vui lòng khoanh vùng vật thể chưa được phát hiện. Nếu vẫn không được phát hiện, vui lòng tra cứu thủ công';
const noDetectionWarningEn='No detected objects does not mean the image contains no such material. Please draw a region around the missed object. If it is still not detected, look it up manually.';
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
  const section=useReveal<HTMLElement>();const input=useRef<HTMLInputElement>(null);const cameraInput=useRef<HTMLInputElement>(null);const cameraVideo=useRef<HTMLVideoElement>(null);const cameraStream=useRef<MediaStream|null>(null);const cameraRequest=useRef(0);const [showBoxes,setShowBoxes]=useState(true);const[dragging,setDragging]=useState(false);
  const [drawMode,setDrawMode]=useState(false);const [draft,setDraft]=useState<{start:ImagePoint;end:ImagePoint}|null>(null);
  const [replay,setReplay]=useState(0);
  const draftRef=useRef<{start:ImagePoint;end:ImagePoint}|null>(null);
  const [drawError,setDrawError]=useState('');
  const [sessions,setSessions]=useState<Record<string,ItemSession>>({});
  const [pasteHint,setPasteHint]=useState('');
  const [pasteNote,setPasteNote]=useState('');
  const [cameraOpen,setCameraOpen]=useState(false);
  const [cameraStarting,setCameraStarting]=useState(false);
  const [cameraReady,setCameraReady]=useState(false);
  const [cameraError,setCameraError]=useState('');
  const chooseFile=useCallback((file:File)=>{
    setPasteHint('');
    setPasteNote('');
    p.onChoose(file);
  },[p.onChoose]);
  const stopCamera=useCallback(()=>{
    cameraStream.current?.getTracks().forEach(track=>track.stop());
    cameraStream.current=null;
    if(cameraVideo.current){
      cameraVideo.current.srcObject=null;
    }
  },[]);
  useEffect(()=>()=>{cameraRequest.current+=1;stopCamera();},[stopCamera]);
  useEffect(()=>{
    if(cameraOpen&&!cameraStarting&&cameraStream.current&&cameraVideo.current){
      cameraVideo.current.srcObject=cameraStream.current;
    }
  },[cameraOpen,cameraStarting]);
  const closeCamera=useCallback(()=>{
    cameraRequest.current+=1;
    stopCamera();
    setCameraOpen(false);
    setCameraStarting(false);
    setCameraReady(false);
    setCameraError('');
  },[stopCamera]);
  useEffect(()=>{
    if(!cameraOpen)return;
    function onKeyDown(event:globalThis.KeyboardEvent){
      if(event.key==='Escape')closeCamera();
    }
    window.addEventListener('keydown',onKeyDown);
    return ()=>window.removeEventListener('keydown',onKeyDown);
  },[cameraOpen,closeCamera]);
  async function openCamera(){
    setCameraError('');
    setCameraReady(false);
    if(window.isSecureContext===false){
      setCameraOpen(true);
      setCameraError(t('Camera chỉ hoạt động trên HTTPS hoặc localhost.','Camera access requires HTTPS or localhost.'));
      return;
    }
    const getUserMedia=navigator.mediaDevices?.getUserMedia;
    if(!getUserMedia){
      cameraInput.current?.click();
      return;
    }
    const requestId=++cameraRequest.current;
    stopCamera();
    setCameraOpen(true);
    setCameraStarting(true);
    try{
      const stream=await getUserMedia.call(navigator.mediaDevices,{video:{facingMode:'environment'}});
      if(requestId!==cameraRequest.current){
        stream.getTracks().forEach(track=>track.stop());
        return;
      }
      cameraStream.current=stream;
      setCameraStarting(false);
    }catch(error){
      if(requestId!==cameraRequest.current)return;
      stopCamera();
      const name=error instanceof Error?error.name:'';
      setCameraError(name==='NotAllowedError'||name==='SecurityError'
        ?t('Quyền truy cập camera bị từ chối. Hãy cấp quyền camera trong trình duyệt rồi thử lại.','Camera access was denied. Allow camera access in your browser and try again.')
        :name==='NotFoundError'||name==='DevicesNotFoundError'
          ?t('Không tìm thấy camera trên thiết bị này.','No camera was found on this device.')
          :t('Không thể mở camera. Hãy thử lại hoặc chọn ảnh từ thiết bị.','Could not open the camera. Try again or choose an image from your device.'));
      setCameraStarting(false);
    }
  }
  function capturePhoto(){
    const video=cameraVideo.current;
    if(!video||!video.videoWidth||!video.videoHeight){
      setCameraError(t('Camera chưa sẵn sàng. Hãy đợi hình ảnh xuất hiện rồi thử lại.','The camera is not ready yet. Wait for the preview and try again.'));
      return;
    }
    const canvas=document.createElement('canvas');
    canvas.width=video.videoWidth;
    canvas.height=video.videoHeight;
    const context=canvas.getContext('2d');
    if(!context){
      setCameraError(t('Không thể tạo ảnh từ camera. Hãy thử lại hoặc chọn ảnh từ thiết bị.','Could not capture an image from the camera. Try again or choose an image from your device.'));
      return;
    }
    try{
      context.drawImage(video,0,0,canvas.width,canvas.height);
    }catch{
      setCameraError(t('Không thể chụp ảnh từ camera. Hãy thử lại.','Could not capture a photo. Please try again.'));
      return;
    }
    const requestId=cameraRequest.current;
    stopCamera();
    canvas.toBlob(blob=>{
      if(requestId!==cameraRequest.current)return;
      if(!blob){
        setCameraError(t('Không thể tạo ảnh JPEG từ camera. Hãy thử lại.','Could not create a JPEG image from the camera. Please try again.'));
        return;
      }
      cameraRequest.current+=1;
      setCameraOpen(false);
      setCameraReady(false);
      setCameraError('');
      chooseFile(new File([blob],`camera-${Date.now()}.jpg`,{type:'image/jpeg'}));
    },'image/jpeg',0.92);
  }
  useEffect(()=>{setSessions({});setPasteHint('');setPasteNote('');},[p.scanContextKey]);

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
  const material=(id:string)=>{const entry=p.materials.find(m=>m.id===id);return entry?localizeMaterial(entry,language):undefined;};
  function drop(e:DragEvent){e.preventDefault();setDragging(false);const f=e.dataTransfer.files[0];if(f)chooseFile(f);}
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
  const warnings=(p.scan?.warnings??[]).map(w=>{
    if(p.scan?.mode==='demo'&&/minh họa/i.test(w))return 'Ảnh mẫu trình diễn quy trình nhận diện với các khung vật thể minh họa.';
    if(w===noDetectionWarningVi)return t(noDetectionWarningVi,noDetectionWarningEn);
    return w;
  });

  const basketPrompt=presentDetections.length>0
    ?language==='en'
      ?`I scanned ${presentDetections.length} items: ${presentDetections.map((d,idx)=>`#${idx+1} ${material(p.corrections[d.id]??d.category_id??'')?.name||'unclassified item'} (${d.quick_card?.bin_label||'unclassified'})`).join('; ')}. Please suggest a practical and safe order for handling this batch.`
      :`Mình vừa quét ảnh gồm ${presentDetections.length} món: ${presentDetections.map((d,idx)=>`#${idx+1} ${d.item_name_vi||material(p.corrections[d.id]??d.category_id??'')?.name||d.label} (${d.quick_card?.bin_label||d.category_id||'chưa rõ'})`).join('; ')}. Hãy hướng dẫn mình thứ tự xử lý gọn và an toàn cho khay rác này.`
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
      <input ref={input} type="file" accept="image/jpeg,image/png,image/webp" hidden onChange={e=>{if(e.target.files?.[0])chooseFile(e.target.files[0]);e.currentTarget.value='';}}/>
      <input ref={cameraInput} type="file" accept="image/*" capture="environment" hidden onChange={e=>{if(e.target.files?.[0])chooseFile(e.target.files[0]);e.currentTarget.value='';}}/>
      <div className="upload-column">
      <div className={`upload-box${dragging?' drag':''}`} role="group" aria-label={t('Kéo thả ảnh hoặc chọn ảnh để phân loại','Drop or choose an image to classify')} onClick={e=>{if(!(e.target as HTMLElement).closest('button'))input.current?.click();}} onDragOver={e=>{e.preventDefault();setDragging(true);}} onDragLeave={()=>setDragging(false)} onDrop={drop}>
        <span className="upload-icon"><ImagePlus size={47} strokeWidth={1.2}/></span><span className="upload-heading">{t('Đưa ảnh vào hệ thống','Add an image')}</span><span className="upload-help">{t('Kéo thả, dán ảnh (Ctrl+V)','Drag, paste (Ctrl+V)')}<br/>{t('hoặc chọn từ thiết bị của bạn.','or choose it from your device.')}</span><button className="choose" type="button" onClick={()=>input.current?.click()}><Upload size={15}/> &nbsp; {t('Chọn ảnh từ thiết bị','Choose an image')}</button><button className="camera-btn" type="button" onClick={()=>void openCamera()}><Camera size={15}/>{t('Chụp ảnh','Take a photo')}</button><span className="upload-note">JPG, PNG, WebP · {t('tối đa','up to')} 10 MB<br/>{t('Xử lý hoàn toàn local qua YOLO + CLIP.','Processed locally via YOLO + CLIP.')}</span>
      </div>
      <button className="paste-btn" type="button" onClick={pasteFromClipboard} disabled={p.busy}><ClipboardPaste size={14}/> {t('Dán ảnh (Ctrl+V)','Paste image (Ctrl+V)')}</button>
      {pasteHint&&<p className="paste-note is-ok" role="status">{pasteHint}</p>}
      {pasteNote&&<p className="paste-note" role="status">{pasteNote}</p>}
      </div>
      {cameraOpen&&<div className="camera-backdrop" onMouseDown={event=>{if(event.target===event.currentTarget)closeCamera();}}>
        <section className="camera-dialog" role="dialog" aria-modal="true" aria-labelledby="camera-dialog-title">
          <div className="camera-dialog-head"><h3 id="camera-dialog-title">{t('Chụp ảnh','Take a photo')}</h3><button type="button" className="camera-close" onClick={closeCamera} aria-label={t('Đóng camera','Close camera')}><X size={18}/></button></div>
          {cameraError?<p className="camera-message" role="alert">{cameraError}</p>:cameraStarting?<p className="camera-message" role="status">{t('Đang mở camera…','Opening camera…')}</p>:<video ref={cameraVideo} className="camera-video" autoPlay muted playsInline aria-label={t('Xem trước camera','Live camera preview')} onLoadedMetadata={()=>setCameraReady(true)}/>}
          <div className="camera-actions">
            <button type="button" className="camera-cancel" onClick={closeCamera}>{t('Hủy','Cancel')}</button>
            <button type="button" className="camera-capture" onClick={capturePhoto} disabled={!cameraReady||cameraStarting||Boolean(cameraError)}><Camera size={16}/>{t('Chụp','Capture')}</button>
          </div>
        </section>
      </div>}
      <div className={`preview${p.busy?' is-scanning':''}${p.preview?' has-image':''}${p.scan?' has-result':''}${cinematic?' is-cinematic':''}`} id="studio-preview">
        {p.preview?<img key={`photo-${cinematicKey}`} src={p.preview} alt={`${t('Ảnh cần phân loại','Image to classify')}: ${p.file?.name??t('ảnh đã chọn','selected image')}`}/>:<div className="preview-placeholder"><ImagePlus size={29}/><strong>{t('Ảnh sẽ xuất hiện tại đây','Your image will appear here')}</strong><span>{t('CHỜ ẢNH ĐẦU VÀO','WAITING FOR IMAGE')}</span></div>}
        {cinematic&&<div className="cinematic-lock" key={`lock-${cinematicKey}`} aria-hidden="true"><span className="cinematic-reticle"/><span className="cinematic-sweep"/><span className="cinematic-readout">SOICTERRA / 2-STAGE LOCK</span></div>}
        {p.scan&&p.preview&&(showBoxes||drawMode)&&<svg key={`boxes-${cinematicKey}`} className={`box-overlay${drawMode?' draw-mode':''}`} viewBox={`0 0 ${p.scan.image_width} ${p.scan.image_height}`} preserveAspectRatio="xMidYMid meet" role="img" aria-label={drawMode?t('Kéo để khoanh vùng vật thể bị bỏ sót','Drag to mark a missed object'):t(`${presentDetections.length} bounding box từ API`,`${presentDetections.length} bounding box${presentDetections.length===1?'':'es'} from API`)} onPointerDown={pointerDown} onPointerMove={pointerMove} onPointerUp={pointerUp} onPointerCancel={()=>{draftRef.current=null;setDraft(null);}}>
          {drawMode&&<rect className="draw-hit-area" x="0" y="0" width={p.scan.image_width} height={p.scan.image_height} fill="transparent"/>}
          {showBoxes&&presentDetections.map((d,i)=>{const category=p.corrections[d.id]??d.category_id??'';const[x1,y1,x2,y2]=d.bbox_xyxy;const rawTitle=material(category)?.name??(language==='en'?'Detected item':d.item_name_vi||d.label);const titleText=rawTitle.length>26?`${rawTitle.slice(0,25)}…`:rawTitle;return <g className="detected-box" style={{animationDelay:cinematic?`${620+Math.min(i,6)*170}ms`:`${Math.min(i,6)*110}ms`}} key={d.id} onClick={()=>!drawMode&&p.onSelect(d.id)} onKeyDown={e=>!drawMode&&boxKey(e,d.id)} tabIndex={drawMode?-1:0} role="button" aria-pressed={p.selected===d.id} aria-label={t(`${material(category)?.name??d.label}, vật thể ${i+1}`,`${material(category)?.name??'Detected item'}, item ${i+1}`)}>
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
          <div className="results-note">Taxonomy {p.scan.taxonomy_version} · {p.scan.stage2_enabled?`Stage 1: ${p.scan.stage1_ms ?? '—'} ms · Stage 2 CLIP (Support-Only): ${p.scan.stage2_ms ?? '—'} ms`:t(`${p.scan.supported_category_ids.length} lớp YOLO`,`${p.scan.supported_category_ids.length} YOLO classes`)}{p.scan.filtered_non_waste?t(` · Đã lọc ${p.scan.filtered_non_waste} khung nhiễu`,` · Filtered ${p.scan.filtered_non_waste} non-waste boxes`):''}.</div>
          {warnings.map((w,i)=><p className="result-warning" role="status" key={i}>{w}</p>)}
          <button className="choose region-action" type="button" aria-pressed={drawMode} disabled={p.regionBusy} onClick={()=>{setDrawMode(value=>!value);setDraft(null);draftRef.current=null;setDrawError('');}}>{p.regionBusy?t('Đang nhận diện lại vùng…','Re-analyzing region…'):drawMode?t('Hủy khoanh vùng','Cancel region'):t('Khoanh vật thể bị bỏ sót','Mark a missed object')}</button>
          {drawMode&&<p className="results-note" role="status">{t('Kéo trực tiếp trên ảnh để chọn một vùng hình chữ nhật. YOLO + CLIP sẽ nhận diện riêng vùng này.','Drag on the image to select a rectangular region. YOLO + CLIP will analyze that region separately.')}</p>}
          {(drawError||p.regionError)&&<p className="result-warning" role="alert">{drawError||p.regionError} {t('Bạn vẫn có thể tra cứu KB thủ công.','You can still browse the knowledge base manually.')}</p>}
          {p.scan.mode==='real'&&!p.scan.detections.length&&<p className="result-warning">{t('Không có phát hiện thuộc lớp mô hình đang hỗ trợ. Hãy khoanh vùng vật thể hoặc tra cứu KB bên dưới.','No objects matched the model’s supported classes. Draw a region or browse the knowledge base below.')}</p>}
          <div className="result-list" aria-label={t('Danh sách vật thể được trả về từ API','Objects returned by the API')}>{presentDetections.map((d,i)=>{const id=p.corrections[d.id]??d.category_id??'';const displayTitle=language==='en'?(material(id)?.name??'Detected item'):(p.corrections[d.id]?(material(id)?.name??id):(d.item_name_vi||material(id)?.name||d.label));return <article className={`result-card${p.selected===d.id?' selected':''}`} style={{animationDelay:`${Math.min(i,6)*110}ms`}} key={d.id}>
            <button className="result-select" aria-pressed={p.selected===d.id} aria-label={t(`Chọn vật thể ${i+1}: ${material(id)?.name??d.label}`,`Select item ${i+1}: ${material(id)?.name??'Detected item'}`)} onClick={()=>p.onSelect(d.id)}><span className="result-icon" style={{color:palette[id]??'#cb1028'}}>{String(i+1).padStart(2,'0')}</span><span className="result-text"><b>{displayTitle}</b><small>{p.corrections[d.id]?t(`Đã sửa nhãn · YOLO gợi ý: ${d.label}`,`Label corrected · YOLO suggested: ${d.label}`):d.stage2_override&&d.override_note_vi?(language==='en'?'Model override applied':d.override_note_vi):d.origin==='manual'?t('Vùng khoanh · chưa nhận diện','Marked region · not identified'):d.origin==='illustration'?t('Phát hiện minh họa','Illustrative detection'):d.match_status==='matched'?t(`Nhóm ${material(id)?.name??id} · CLIP chi tiết hóa`,`${material(id)?.name??id} group · refined by CLIP`):d.match_status==='unknown_object'?t(`Nhóm ${material(id)?.name??id} · Hướng dẫn chung`,`${material(id)?.name??id} group · general guidance`):t('Nhãn YOLO','YOLO label')}</small>{d.quick_card&&!p.corrections[d.id]&&<small style={{color:d.quick_card.bin_color,fontWeight:700}}>{streamName(d.quick_card.stream_id,language,d.quick_card.bin_label)}</small>}{sessions[`${p.scanContextKey}:${d.id}`]?.recommendation?.status==='complete'&&<small>{t('Đã có hướng dẫn chi tiết','Detailed guidance is ready')}</small>}</span><span className="score" title={t('Độ tin cậy mô hình YOLO','YOLO model confidence')}>{p.scan!.mode==='real'&&d.confidence!=null?`${Math.round(d.confidence*100)}%`:'—'}</span></button>
            <div className="result-actions"><label className="sr-only" htmlFor={`correction-${d.id}`}>{t(`Sửa nhãn vật thể ${i+1}`,`Edit label for item ${i+1}`)}</label><select id={`correction-${d.id}`} value={id} onChange={e=>{clearSession(d.id);p.onCorrect(d,e.target.value);}}><option value="">{t('Chưa xác định','Unclassified')}</option>{p.materials.map(m=><option key={m.id} value={m.id}>{localizeMaterial(m,language).name}{p.supportedIds.includes(m.id)?'':t(' · tra cứu tay',' · manual lookup')}</option>)}</select><button title={t('Loại bỏ vật thể này','Remove this item')} aria-label={t(`Loại bỏ vật thể ${i+1}`,`Remove item ${i+1}`)} onClick={()=>{clearSession(d.id);p.onExclude(d.id);}}><X size={15}/></button></div>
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
      <div className="studio-guidance-intro"><span className="section-n">{t('HƯỚNG XỬ LÝ · STAGE 2 + KB','HANDLING GUIDANCE · STAGE 2 + KB')}</span><h3>{t('THẺ HÀNH ĐỘNG & LỜI KHUYÊN TỪNG ĐỒ VẬT','ACTION CARDS & ITEM-BY-ITEM GUIDANCE')}</h3><p>{t('YOLO chốt nhóm vật liệu → Stage 2 CLIP phân loại chi tiết món đồ trong đúng nhóm đó để mở ngay Thẻ hành động. Bạn có thể bấm chip để chỉnh tình trạng hoặc tra cứu toàn bộ KB bên dưới.','YOLO selects a material group → Stage 2 CLIP identifies the specific item within that group and opens its Action Card. Use the chips to update its condition, or browse the full knowledge base below.')}</p></div>
      {presentDetections.length>0&&<div className="session-basket-bar">
        <div className="session-basket-chips">
          <strong>{t(`Khay phiên quét (${presentDetections.length}):`,`Scan session (${presentDetections.length}):`)}</strong>
          {presentDetections.map((d,i)=><button type="button" key={d.id} className="session-basket-chip" style={{borderLeftColor:d.quick_card?.bin_color??palette[d.category_id??'']??'#94a3b8'}} onClick={()=>p.onSelect(d.id)}>#{i+1} {language==='en'?material(p.corrections[d.id]??d.category_id??'')?.name??'Detected item':d.item_name_vi||d.label} · {d.quick_card?streamName(d.quick_card.stream_id,language,d.quick_card.bin_label):language==='en'?'Collection':d.category_id}</button>)}
        </div>
        {p.onAskAssistant&&<button type="button" className="action-chat-btn" onClick={()=>p.onAskAssistant?.({prompt:basketPrompt})}><MessageCircle size={14}/> {t('Hỏi Trợ lý xử lý khay này','Ask the assistant about this batch')}</button>}
      </div>}
      {selectedDetection&&<ActionCard detection={selectedDetection} selectedCategory={selectedCategory} correctionCategory={selectedCorrection} onAskAssistant={p.onAskAssistant} onSelectObjectId={(objId)=>updateSession({confirmedObjectId:objId,answers:{},recommendation:null})}/>}
      {selectedDetection&&<p className="result-warning">{t(`Vật thể ${String(p.scan!.detections.findIndex(d=>d.id===selectedDetection.id)+1).padStart(2,'0')} · YOLO gợi ý: ${selectedDetection.label} (${selectedDetection.yolo_category_id??selectedDetection.category_id??'chưa xác định'}). Nhóm đang chọn: ${material(selectedCategory)?.name??(selectedCategory||'chưa xác định')}.`,`Item ${String(p.scan!.detections.findIndex(d=>d.id===selectedDetection.id)+1).padStart(2,'0')} · YOLO suggestion: ${selectedDetection.label} (${selectedDetection.yolo_category_id??selectedDetection.category_id??'unclassified'}). Selected group: ${material(selectedCategory)?.name??(selectedCategory||'unclassified')}.`)}</p>}
      <details className="manual-kb-drawer" open={p.selected==='manual'||!selectedDetection?.quick_card}>
        <summary>{t('Tra cứu thủ công & điền bảng câu hỏi đầy đủ (201 đồ vật trong KB)','Manual lookup & full questionnaire (201 KB items)')}</summary>
        <RecommendationWizard key={`${sessionKey}:${selectedCategory}`} categoryId={selectedCategory} detectedCategoryId={detectedCategoryId} source={recommendationSource} session={session} onSessionChange={updateSession}/>
      </details>
    </div>}
    <div className="studio-tools"><span className="tiny"><ShieldCheck size={13}/> {t('YOLO26s + Local CLIP + KB 201 đồ vật đồng bộ từ FastAPI (100% local).','YOLO26s + Local CLIP + 201-item KB synchronized from FastAPI (100% local).')}</span><button className="textbtn" onClick={p.onDemo} disabled={p.busy||p.regionBusy}><ScanLine size={13}/> {t('Chạy ảnh mẫu qua API','Run sample image via API')}</button></div>
  </div></section>;
}
