import { useRef, useState, type DragEvent, type KeyboardEvent } from 'react';
import { ArrowRight, ImagePlus, LoaderCircle, RotateCcw, ScanLine, ShieldCheck, Trash2, Upload, X } from 'lucide-react';
import type { Detection, Material, Scan } from '../types';
import { useReveal } from '../lib/useReveal';
import { localizeMaterial, useLanguage } from '../lib/language';

const palette:Record<string,string>={plastic:'#d91e35',paper:'#d5a829',metal:'#389783',glass:'#629cb4',organic:'#5a9470',battery:'#a95d57',textile:'#9878a0',e_waste:'#756a98'};
type Props={file:File|null;preview:string;scan:Scan|null;materials:Material[];quickAdvice:Material|null;quickAdviceError:boolean;supportedIds:string[];busy:boolean;error:string;onChoose:(file:File)=>void;onAnalyze:()=>void;onDemo:()=>void;onCorrect:(d:Detection,id:string)=>void;onExclude:(id:string)=>void;onSelect:(id:string)=>void;selected:string|null;onManual:(id:string)=>void;active:string[];manual:string[];corrections:Record<string,string>;excluded:string[]};

export function ScanStudio(p:Props){
  const {language,t}=useLanguage();
  const section=useReveal<HTMLElement>();const input=useRef<HTMLInputElement>(null);const [showBoxes,setShowBoxes]=useState(true);const[dragging,setDragging]=useState(false);
  const material=(id:string)=>{const found=p.materials.find(m=>m.id===id);return found?localizeMaterial(found,language,found.translation):undefined;};
  const categoryNames:Record<string,{vi:string;en:string}>={plastic:{vi:'Nhựa',en:'Plastic'},paper:{vi:'Giấy / bìa',en:'Paper'},metal:{vi:'Kim loại',en:'Metal'},glass:{vi:'Thủy tinh',en:'Glass'},organic:{vi:'Rác hữu cơ',en:'Organic waste'},textile:{vi:'Vải / quần áo',en:'Textile'}};
  const materialName=(id:string)=>material(id)?.name??categoryNames[id]?.[language];
  function drop(e:DragEvent){e.preventDefault();setDragging(false);const f=e.dataTransfer.files[0];if(f)p.onChoose(f);}
  function boxKey(e:KeyboardEvent<SVGGElement>,id:string){if(e.key==='Enter'||e.key===' '){e.preventDefault();p.onSelect(id);}}
  const presentDetections=p.scan?.detections.filter(d=>!p.excluded.includes(d.id))??[];
  const current=p.quickAdvice?.id===p.selected?localizeMaterial(p.quickAdvice,language,p.quickAdvice.translation):material(p.selected??'');
  const warnings=(p.scan?.warnings??[]).map(w=>p.scan?.mode==='demo'&&(/minh họa|example boxes/i.test(w))?t('Ảnh mẫu trình diễn quy trình nhận diện với các khung vật thể minh họa.','The sample image shows example detection boxes.'):(/Không phát hiện được vật thể|No detections/i.test(w))?t('Không phát hiện được vật thể không có nghĩa là ảnh không chứa vật liệu đó.','No detections does not mean the image contains no waste.'):w);
  return <section ref={section} className="section" id="studio" aria-labelledby="studio-title"><div className="wrap">
    <div className="section-head reveal"><div><div className="section-n">02 / INTERACTIVE SCAN EXPERIENCE</div><h2 className="section-title" id="studio-title">SCAN STUDIO</h2></div><p className="section-sub">{t('Tải ảnh để phân tích qua FastAPI hoặc chạy ảnh mẫu trong chế độ demo.','Upload an image for FastAPI analysis, or run the sample in demo mode.')}</p></div>
    <div className="scan-panel reveal">
      <input ref={input} type="file" accept="image/jpeg,image/png,image/webp" capture="environment" hidden onChange={e=>{if(e.target.files?.[0])p.onChoose(e.target.files[0]);e.currentTarget.value='';}}/>
      <button className={`upload-box${dragging?' drag':''}`} type="button" onClick={()=>input.current?.click()} onDragOver={e=>{e.preventDefault();setDragging(true);}} onDragLeave={()=>setDragging(false)} onDrop={drop} aria-label={t('Kéo thả ảnh hoặc chọn ảnh để phân loại','Drop or choose an image to classify')}>
        <span className="upload-icon"><ImagePlus size={47} strokeWidth={1.2}/></span><span className="upload-heading">{t('Đưa ảnh vào hệ thống','Add an image')}</span><span className="upload-help">{t('Kéo và thả ảnh vào đây','Drag and drop an image here')}<br/>{t('hoặc chọn từ thiết bị của bạn.','or choose it from your device.')}</span><span className="choose"><Upload size={15}/> &nbsp; {t('Chọn ảnh từ thiết bị','Choose an image')}</span><span className="upload-note">JPG, PNG, WebP · {t('tối đa','up to')} 10 MB<br/>{t('Ảnh được gửi tới máy chủ để phân tích.','Images are sent to the server for analysis.')}</span>
      </button>
      <div className={`preview${p.busy?' is-scanning':''}`}>
        {p.preview?<img src={p.preview} alt={`${t('Ảnh cần phân loại','Image to classify')}: ${p.file?.name??t('ảnh đã chọn','selected image')}`}/>:<div className="preview-placeholder"><ImagePlus size={29}/><strong>{t('Ảnh sẽ xuất hiện tại đây','Your image will appear here')}</strong><span>{t('CHỜ ẢNH ĐẦU VÀO','WAITING FOR IMAGE')}</span></div>}
        {p.scan&&p.preview&&showBoxes&&<svg className="box-overlay" viewBox={`0 0 ${p.scan.image_width} ${p.scan.image_height}`} preserveAspectRatio="xMidYMid meet" role="img" aria-label={`${presentDetections.length} ${t('khung phát hiện từ API','detection boxes from API')}`}>
          {presentDetections.map((d,i)=>{const id=p.corrections[d.id]??d.category_id??'';const[x1,y1,x2,y2]=d.bbox_xyxy;return <g key={d.id} onClick={()=>p.onSelect(id)} onKeyDown={e=>boxKey(e,id)} tabIndex={0} role="button" aria-label={`${materialName(id)??d.label}, ${t('vật thể','object')} ${i+1}`}>
            <rect x={x1} y={y1} width={x2-x1} height={y2-y1} fill="none" stroke={palette[id]??'#cb1028'} strokeWidth={Math.max(2,p.scan!.image_width/420)}/>
            <text x={x1+5} y={Math.max(20,y1-6)} fill={palette[id]??'#cb1028'} fontFamily="Arial,sans-serif" fontWeight="700" fontSize={Math.max(14,p.scan!.image_width/48)}>{materialName(id)??d.label}{p.scan!.mode==='real'&&d.confidence!=null?` ${Math.round(d.confidence*100)}%`:''}</text>
          </g>;})}
        </svg>}
        {p.busy&&<span className="scan-beam" aria-hidden="true"/>}
        <span className="corner tl" aria-hidden="true"/><span className="corner br" aria-hidden="true"/>
        <div className="preview-top"><span className="tiny-pill" id="photo-label">{p.file?p.file.name.slice(0,38):'PHOTO INPUT'}</span><span className={`tiny-pill demo-pill`}>{p.scan?.mode==='real'?'AI · LIVE':p.scan?.mode==='demo'?t('ẢNH MẪU · DEMO','SAMPLE IMAGE · DEMO'):p.file?'READY':'WAITING'}</span></div>
        <div className="preview-bottom"><span>{p.scan?`${p.scan.detections.length} detections · ${p.scan.image_width} × ${p.scan.image_height}`:p.file?`${(p.file.size/1024/1024).toFixed(2)} MB · preview`:'Bounding boxes · class · confidence'}</span><span>⌗ &nbsp; SOICTERRA</span></div>
      </div>
      <div className="results" aria-live="polite">
        <h3 className="results-title">{p.busy?t('ĐANG PHÂN TÍCH…','ANALYZING…'):p.scan?`${t('KẾT QUẢ','RESULTS')} (${presentDetections.length})`:t('KẾT QUẢ PHÂN TÍCH','SCAN RESULTS')}</h3>
        {p.scan?<>
          <div className="result-meta"><span className={`badge ${p.scan.mode==='demo'?'demo':''}`}>{p.scan.mode==='demo'?t('DEMO · ẢNH MẪU','DEMO · SAMPLE IMAGE'):t('AI · KẾT QUẢ MÔ HÌNH','AI · MODEL RESULT')}</span>{p.scan.mode==='demo'?<span className="badge">{t('TRÌNH DIỄN API','API DEMO')}</span>:p.scan.model_version&&<span className="badge">{p.scan.model_version}</span>}</div>
          <div className="results-note">Taxonomy {p.scan.taxonomy_version} · {p.scan.supported_category_ids.length} {t('lớp được API hỗ trợ','API-supported classes')}.</div>
          {warnings.map((w,i)=><p className="result-warning" role="status" key={i}>{w}</p>)}
          {p.scan.mode==='real'&&!p.scan.detections.length&&<p className="result-warning">{t('Không có phát hiện thuộc lớp mô hình đang hỗ trợ. Hãy thử tra cứu hoặc thêm nhãn thủ công.','No objects matched the model’s supported classes. Try the library or add a manual label.')}</p>}
          <div className="result-list" aria-label={t('Danh sách vật thể được trả về từ API','Objects returned by the API')}>{presentDetections.map((d,i)=>{const id=p.corrections[d.id]??d.category_id??'';return <article className={`result-card${p.selected===id?' selected':''}`} key={d.id}>
            <button className="result-select" onClick={()=>p.onSelect(id)}><span className="result-icon" style={{color:palette[id]??'#cb1028'}}>{String(i+1).padStart(2,'0')}</span><span className="result-text"><b>{materialName(id)??d.label}</b><small>{p.corrections[d.id]?t('Nhãn đã hiệu chỉnh','Label corrected'):d.origin==='illustration'?t('Phát hiện minh họa','Example detection'):d.origin==='ai'?'AI detection':t('Nguồn API','API result')}</small></span><span className="score">{p.scan!.mode==='real'&&d.confidence!=null?`${Math.round(d.confidence*100)}%`:'—'}</span></button>
            <div className="result-actions"><label className="sr-only" htmlFor={`correction-${d.id}`}>{t('Sửa nhãn vật thể','Edit object label')} {i+1}</label><select id={`correction-${d.id}`} value={id} onChange={e=>p.onCorrect(d,e.target.value)}><option value="">{t('Chưa xác định','Unclassified')}</option>{p.materials.map(m=><option key={m.id} value={m.id}>{materialName(m.id)??m.name}{p.supportedIds.includes(m.id)?'':` · ${t('tra cứu tay','lookup only')}`}</option>)}</select><button title={t('Loại bỏ vật thể này','Remove this object')} aria-label={`${t('Loại bỏ vật thể','Remove object')} ${i+1}`} onClick={()=>p.onExclude(d.id)}><X size={15}/></button></div>
          </article>;})}</div>
          {!p.scan!.detections.length&&<div className="result-empty">{t('Không phát hiện lớp vật liệu được hỗ trợ trong ảnh. Chọn nhóm vật liệu bên dưới để tra cứu thêm.','No supported materials found. Choose a material below to look it up.')}</div>}
          <div className="result-count">{p.active.length} {t('nhóm vật liệu đang được xem xét','materials in review')} · {p.manual.length} {t('nhãn tự chọn','manual labels')}</div>
          <label className="manual-field">{t('THÊM NHÓM VẬT LIỆU THỦ CÔNG','ADD A MATERIAL MANUALLY')}<select value="" onChange={e=>e.target.value&&p.onManual(e.target.value)}><option value="">+ {t('Chọn để tra cứu','Choose a material')}</option>{p.materials.filter(m=>!p.active.includes(m.id)).map(m=><option key={m.id} value={m.id}>{materialName(m.id)??m.name}{p.supportedIds.includes(m.id)?` · ${t('model hỗ trợ','AI supported')}`:` · ${t('chỉ tra cứu','lookup only')}`}</option>)}</select></label>
          {p.active.length>0&&<div className="result-summary">{p.active.map(id=>{const m=material(id);return m?<p key={id}><b>{m.name}:</b> {m.do[0]} {m.caution}</p>:null})}</div>}
          {current&&<div className="feedback"><b>{current.name.toLocaleUpperCase(language)} / {t('HƯỚNG DẪN','GUIDE')}</b><br/>{p.quickAdviceError&&<p role="status">{t('Không tải được hướng dẫn nhanh từ API. Đang hiển thị hướng dẫn trong thư viện.','Could not load quick advice from the API. Showing the library guidance.')}</p>}<p>{current.description}</p><strong>✓ {t('NÊN LÀM','DO')}</strong><p>{current.do.join(' ')}</p><strong>× {t('TRÁNH LÀM','AVOID')}</strong><p>{current.avoid.join(' ')}</p><strong>! {t('LƯU Ý','NOTE')}</strong><p>{current.caution} {current.tip}</p></div>}
        </>:<>
          <div className="results-note">{t('Kết quả có confidence, lớp và hướng dẫn theo từng vật thể.','Results include confidence, category, and guidance for each object.')}</div>
          <div className="result-empty">{p.busy?t('Đang chờ phản hồi FastAPI.','Waiting for a response from FastAPI.'):t('Chọn ảnh để bắt đầu. Ảnh mẫu chạy qua API và kết quả hiển thị theo chế độ demo.','Choose an image to start. The sample runs through the API in demo mode.')}</div>
        </>}
        {p.error&&<div className="feedback error-feedback" role="alert"><b>{t('KHÔNG THỂ PHÂN TÍCH','SCAN FAILED')}</b><br/>{p.error}</div>}
        <button className="choose" disabled={!p.file||p.busy} onClick={p.onAnalyze}>{p.busy?<><LoaderCircle size={15} className="spin"/> {t('Đang gửi ảnh…','Uploading image…')}</>:<><ScanLine size={15}/> {t('Phân tích ảnh','Analyze image')} <ArrowRight size={15}/></>}</button>
        {p.scan&&<div className="studio-tools-inline"><button className="textbtn" onClick={()=>setShowBoxes(v=>!v)}>{showBoxes?t('Ẩn khung nhận diện','Hide detection boxes'):t('Hiện khung nhận diện','Show detection boxes')}</button><button className="textbtn" onClick={()=>input.current?.click()}><RotateCcw size={13}/> {t('Đổi ảnh','Change image')}</button></div>}
      </div>
    </div>
    <div className="studio-tools"><span className="tiny"><ShieldCheck size={13}/> {t('Chế độ API, taxonomy và lớp hỗ trợ được đồng bộ từ FastAPI. Ảnh mẫu chạy qua cùng API.','API mode, taxonomy, and supported classes sync from FastAPI. The sample image uses the same API.')}</span><button className="textbtn" onClick={p.onDemo} disabled={p.busy}><ScanLine size={13}/> {t('Chạy ảnh mẫu qua API','Run sample through API')}</button></div>
  </div></section>;
}
