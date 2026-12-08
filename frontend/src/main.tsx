import { StrictMode, useEffect, useMemo, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { SiteHeader } from './components/SiteHeader';
import { Hero } from './components/Hero';
import { StorySection } from './components/StorySection';
import { MissionSection } from './components/MissionSection';
import { ScanStudio } from './components/ScanStudio';
import { TechnologySection } from './components/TechnologySection';
import { KnowledgeSections } from './components/KnowledgeSections';
import { TeamSection } from './components/TeamSection';
import { ClosingSection } from './components/ClosingSection';
import { SiteFooter } from './components/SiteFooter';
import { ChatAssistant } from './components/ChatAssistant';
import { getHealth, getKnowledge, postChat, postRegionScan, postScan } from './lib/api';
import { clampConfidence, DEFAULT_CONFIDENCE, passesConfidence } from './lib/confidence';
import type { Region } from './lib/region';
import { mergeRegionScan } from './lib/regionScan';
import type { ChatMessage, Detection, Health, HistoryEntry, Knowledge, Scan } from './types';
import './style.css';
import { LanguageProvider, useLanguage } from './lib/language';
import { quickSamples } from './content/quickSamples';

const allowedTypes=['image/jpeg','image/png','image/webp'];
const initialChat:ChatMessage[]=[{role:'assistant',text:'Chào bạn, mình là trợ lý của SOICTERRA. Bạn đang băn khoăn về món đồ nào, hoặc chưa biết nên phân loại ra sao? Cứ kể cho mình tình trạng của nó, mình sẽ cùng bạn tìm cách xử lý phù hợp và an toàn nhé.'}];
function readHistory():HistoryEntry[]{try{const value=JSON.parse(localStorage.getItem('wastewise-history')||'[]');return Array.isArray(value)?value:[];}catch{return[];}}
function saveHistory(value:HistoryEntry[]){try{localStorage.setItem('wastewise-history',JSON.stringify(value));}catch{/* Local history is an optional convenience. */}}

function App(){
  const { language, t } = useLanguage();
  const[knowledge,setKnowledge]=useState<Knowledge|null>(null);const[health,setHealth]=useState<Health|null>(null);const[healthError,setHealthError]=useState(false);const[libraryError,setLibraryError]=useState(false);
  const[file,setFile]=useState<File|null>(null);const[preview,setPreview]=useState('');const[scan,setScan]=useState<Scan|null>(null);const[selected,setSelected]=useState<string|null>(null);
  const[manual,setManual]=useState<string[]>([]);const[excluded,setExcluded]=useState<string[]>([]);const[corrections,setCorrections]=useState<Record<string,string>>({});const[busy,setBusy]=useState(false);const[error,setError]=useState('');
  const[regionBusy,setRegionBusy]=useState(false);const[regionError,setRegionError]=useState('');
  const[confidence,setConfidence]=useState(DEFAULT_CONFIDENCE);const confidenceTouched=useRef(false);
  const[chat,setChat]=useState<ChatMessage[]>(()=>language==='en'?[{role:'assistant',text:'Hello, I’m the SOICTERRA assistant. Tell me which item you are unsure about and what condition it is in. I’ll help you think through a safe, practical next step.'}]:initialChat);const[chatBusy,setChatBusy]=useState(false);const[history,setHistory]=useState<HistoryEntry[]>(readHistory);const[scanId,setScanId]=useState<string|null>(null);
  const requestRef=useRef<AbortController|null>(null);const regionRequestRef=useRef<AbortController|null>(null);const requestVersion=useRef(0);const regionRequestVersion=useRef(0);
  useEffect(()=>{getKnowledge().then(setKnowledge).catch(()=>setLibraryError(true));getHealth().then(data=>{setHealth(data);if(!confidenceTouched.current&&typeof data.default_confidence==='number'&&data.default_confidence>=0.05&&data.default_confidence<=0.95){setConfidence(clampConfidence(data.default_confidence));}}).catch(()=>setHealthError(true));return()=>{requestRef.current?.abort();regionRequestRef.current?.abort();};},[]);
  useEffect(()=>{if(!file){setPreview('');return;}const url=URL.createObjectURL(file);setPreview(url);return()=>URL.revokeObjectURL(url);},[file]);
  const materials=knowledge?.materials??[];
  const supportedIds=scan?.supported_category_ids??health?.supported_category_ids??knowledge?.categories.filter(c=>c.detection_supported).map(c=>c.id)??[];
  const isVisibleDetection=(d:Detection,threshold=confidence,nextExcluded=excluded)=>!nextExcluded.includes(d.id)&&passesConfidence(d,threshold);
  const active=useMemo(()=>[...new Set([...(scan?.detections.filter(d=>!excluded.includes(d.id)&&passesConfidence(d,confidence)).map(d=>corrections[d.id]??d.category_id).filter((id):id is string=>!!id)??[]),...manual])],[scan,excluded,corrections,manual,confidence]);
  function changeConfidence(value:number){confidenceTouched.current=true;const next=clampConfidence(value);setConfidence(next);if(scan)setScan(previous=>previous?{...previous,summary:currentSummary(previous.detections,corrections,excluded,manual,previous.summary,next)}:previous);}

  function currentSummary(detections:Detection[], nextCorrections:Record<string,string>, nextExcluded:string[], nextManual:string[], existing:Scan['summary'], threshold=confidence){
    const counts=new Map<string,number>();
    detections.filter(d=>isVisibleDetection(d,threshold,nextExcluded)).forEach(d=>{const id=nextCorrections[d.id]??d.category_id;if(id)counts.set(id,(counts.get(id)??0)+1);});
    nextManual.forEach(id=>counts.set(id,(counts.get(id)??0)+1));
    return [...counts].map(([id,estimated_count])=>{
      const category=knowledge?.categories.find(item=>item.id===id);
      const prior=existing.find(item=>item.category_id===id);
      const materialId=category?.material_id??prior?.material_id??id;
      const name=knowledge?.materials.find(item=>item.id===id)?.name??category?.name_vi??prior?.name??id;
      return {category_id:id,material_id:materialId,advice_id:prior?.advice_id??id,name,estimated_count};
    });
  }

  function choose(next:File){
    requestVersion.current++;regionRequestVersion.current++;requestRef.current?.abort();requestRef.current=null;regionRequestRef.current?.abort();regionRequestRef.current=null;setRegionBusy(false);setRegionError('');setBusy(false);
    if(!allowedTypes.includes(next.type)){setError(t('Chỉ nhận ảnh JPEG, PNG hoặc WebP.','Only JPEG, PNG, or WebP images are accepted.'));return false;}
    if(next.size>10*1024*1024){setError(t('Ảnh phải nhỏ hơn 10 MB.','Image must be smaller than 10 MB.'));return false;}
    setError('');setFile(next);setScan(null);setManual([]);setExcluded([]);setCorrections({});setSelected(null);setScanId(null);return true;
  }
  async function analyzeFile(target:File){
    requestRef.current?.abort();regionRequestVersion.current++;regionRequestRef.current?.abort();regionRequestRef.current=null;setRegionBusy(false);setRegionError('');const version=++requestVersion.current;const controller=new AbortController();requestRef.current=controller;setBusy(true);setError('');setFile(target);setScan(null);setManual([]);setExcluded([]);setCorrections({});setSelected(null);
    const timeout=window.setTimeout(()=>controller.abort(),60_000);
    try{
      const result=await postScan(target,controller.signal,confidence);if(version!==requestVersion.current)return;
      setScan(result);setSelected(result.detections[0]?.id??'manual');const id=crypto.randomUUID();setScanId(id);const detected=result.detections.map(d=>d.category_id).filter((v):v is string=>!!v);const next=[{id,when:new Date().toLocaleString('vi-VN'),detected,final:detected,corrected:false},...history].slice(0,12);setHistory(next);saveHistory(next);
    }catch(e){if(version!==requestVersion.current)return;setError(e instanceof DOMException&&e.name==='AbortError'?t('Quá thời gian chờ phân tích (60 giây). Hãy thử lại với ảnh nhỏ hơn.','Analysis timed out (60 seconds). Try a smaller image.'):e instanceof TypeError?t('Không kết nối được máy chủ. Kiểm tra API rồi thử lại.','Could not connect to the server. Check the API and try again.'):e instanceof Error?e.message:t('Đã có lỗi xảy ra. Hãy thử lại.','Something went wrong. Please try again.'));}
    finally{window.clearTimeout(timeout);if(version===requestVersion.current){setBusy(false);requestRef.current=null;}}
  }
  function analyze(){if(file&&!busy)void analyzeFile(file);}
  function applyRealtimeFreeze(target:File,result:Scan){
    requestVersion.current++;regionRequestVersion.current++;
    requestRef.current?.abort();requestRef.current=null;regionRequestRef.current?.abort();regionRequestRef.current=null;
    setBusy(false);setRegionBusy(false);setError('');setRegionError('');
    setFile(target);setScan(result);setManual([]);setExcluded([]);setCorrections({});
    setSelected(result.detections[0]?.id??'manual');
    const id=crypto.randomUUID();setScanId(id);
    const detected=result.detections.map(d=>d.category_id).filter((value):value is string=>!!value);
    const next=[{id,when:new Date().toLocaleString('vi-VN'),detected,final:detected,corrected:false},...history].slice(0,12);
    setHistory(next);saveHistory(next);
  }
  async function analyzeRegion(box:Region){
    if(!file||!scan||regionBusy||regionRequestRef.current&&!regionRequestRef.current.signal.aborted)return;
    const regionVersion=++regionRequestVersion.current;const controller=new AbortController();regionRequestRef.current=controller;
    const version=requestVersion.current;setRegionBusy(true);setRegionError('');
    const timeout=window.setTimeout(()=>{controller.abort();if(version===requestVersion.current)setRegionError('Nhận diện lại vùng quá 60 giây. Hãy thử vùng nhỏ hơn hoặc tra cứu KB thủ công.');},60_000);
    try{
      const result=await postRegionScan(file,box,controller.signal,confidence);
      if(version!==requestVersion.current||controller.signal.aborted)return;
      const merged=mergeRegionScan(scan,result,box,()=>crypto.randomUUID());
      merged.scan.summary=currentSummary(merged.scan.detections,corrections,excluded,manual,merged.scan.summary);
      setScan(merged.scan);
      setSelected(merged.added[0]?.id??merged.duplicates[0]?.id??selected??'manual');
      if(merged.duplicates.length)setRegionError('Vùng khoanh trùng với vật thể đã nhận diện trước đó; đã giữ nguyên kết quả và mã vật thể cũ.');
    }catch(e){
      if(version!==requestVersion.current||controller.signal.aborted)return;
      setRegionError(e instanceof Error?e.message:'Không thể nhận diện lại vùng khoanh. Hãy thử lại hoặc tra cứu KB thủ công.');
    }finally{window.clearTimeout(timeout);if(version===requestVersion.current&&regionVersion===regionRequestVersion.current){setRegionBusy(false);regionRequestRef.current=null;}}
  }
  async function runQuickDemo(sampleId='mixed'){
    if(busy||regionBusy)return;
    const sample=quickSamples.find(item=>item.id===sampleId)??quickSamples[2];
    const showPreview=()=>document.getElementById('studio-preview')?.scrollIntoView({behavior:window.matchMedia('(prefers-reduced-motion: reduce)').matches?'auto':'smooth',block:'start'});
    showPreview();
    try{const response=await fetch(sample.image);if(!response.ok)throw new Error();const blob=await response.blob();const demo=new File([blob],sample.fileName,{type:'image/jpeg'});if(choose(demo)){await analyzeFile(demo);window.requestAnimationFrame(showPreview);}}
    catch{setError(t('Không tải được ảnh minh họa. Hãy chọn một ảnh từ thiết bị.','Could not load the sample image. Choose an image from your device.'));window.requestAnimationFrame(showPreview);}
  }
  function updateHistory(ids:string[]){if(!scanId)return;setHistory(previous=>{const next=previous.map(item=>item.id===scanId?{...item,final:ids,corrected:ids.slice().sort().join('|')!==(item.detected??[]).slice().sort().join('|')}:item);saveHistory(next);return next;});}
  function correctObject(d:Detection,id:string){const next={...corrections,[d.id]:id};setCorrections(next);setSelected(d.id);if(scan)setScan({...scan,summary:currentSummary(scan.detections,next,excluded,manual,scan.summary)});const adjusted=(scan?.detections??[]).filter(item=>isVisibleDetection(item)).map(item=>next[item.id]??item.category_id).filter((v):v is string=>!!v);updateHistory([...new Set([...adjusted,...manual])]);}
  function excludeObject(id:string){const nextExcluded=[...excluded,id];setExcluded(nextExcluded);if(scan)setScan({...scan,summary:currentSummary(scan.detections,corrections,nextExcluded,manual,scan.summary)});if(selected===id)setSelected(scan?.detections.find(d=>isVisibleDetection(d,confidence,nextExcluded))?.id??'manual');const remaining=(scan?.detections??[]).filter(item=>isVisibleDetection(item,confidence,nextExcluded)).map(item=>corrections[item.id]??item.category_id).filter((v):v is string=>!!v);updateHistory([...new Set([...remaining,...manual])]);}
  function toggleManual(id:string){const next=manual.includes(id)?manual.filter(value=>value!==id):[...manual,id];setManual(next);setSelected('manual');if(scan)setScan({...scan,summary:currentSummary(scan.detections,corrections,excluded,next,scan.summary)});const detected=(scan?.detections??[]).filter(d=>isVisibleDetection(d)).map(d=>corrections[d.id]??d.category_id).filter((v):v is string=>!!v);updateHistory([...new Set([...detected,...next])]);}
  async function ask(message:string){if(chatBusy)return;const history=chat.slice(-8);setChat(v=>[...v,{role:'user',text:message}]);setChatBusy(true);try{const answer=await postChat(message,active,history);setChat(v=>[...v,{role:'assistant',text:answer.answer||t('Mình xin lỗi, hiện mình chưa có câu trả lời đủ chắc chắn. Bạn có thể mô tả thêm món đồ hoặc thử hỏi lại theo cách khác nhé.','I’m sorry, I do not have a reliable answer yet. Could you describe the item or ask in another way?'),source:answer.assistant,groundedIn:answer.grounded_in}]);}catch(error){setChat(v=>[...v,{role:'assistant',text:error instanceof TypeError?t('Mình xin lỗi, hiện kết nối đến trợ lý đang gián đoạn. Bạn vui lòng thử lại sau ít phút; phần tra cứu trong thư viện vẫn có thể giúp bạn tìm hướng xử lý.','I’m sorry, the assistant connection is interrupted. Please try again shortly; you can still browse the knowledge library.'):error instanceof Error?error.message:t('Mình xin lỗi, hiện mình chưa thể trả lời câu hỏi này. Bạn vui lòng thử lại sau ít phút nhé.','I’m sorry, I cannot answer right now. Please try again in a few minutes.') }]);}finally{setChatBusy(false);}}
  function clearHistory(){try{localStorage.removeItem('wastewise-history');}catch{/* Local history is optional. */}setHistory([]);}

  return <><SiteHeader/><main id="main-content">
    <Hero onSample={()=>void runQuickDemo()} supportedCount={supportedIds.length}/>
    <StorySection/><MissionSection/>
    <ScanStudio file={file} preview={preview} scan={scan} scanContextKey={scanId} materials={materials} supportedIds={supportedIds} busy={busy} error={error} regionBusy={regionBusy} regionError={regionError} confidence={confidence} onConfidenceChange={changeConfidence} onRegion={analyzeRegion} onChoose={choose} onAnalyze={analyze} onDemo={()=>void runQuickDemo()} onQuickDemo={id=>void runQuickDemo(id)} onRealtimeFreeze={applyRealtimeFreeze} onCorrect={correctObject} onExclude={excludeObject} onSelect={setSelected} selected={selected} onManual={toggleManual} active={active} manual={manual} corrections={corrections} excluded={excluded}/>
    {libraryError&&<p className="connection-notice" role="status">{t('Không tải được thư viện kiến thức từ API. Hãy kiểm tra kết nối để tra cứu.','Could not load the knowledge library from the API. Check your connection to browse it.')}</p>}
    <TechnologySection health={healthError?null:health} scan={scan} supportedIds={supportedIds}/>
    <KnowledgeSections knowledge={knowledge} supportedIds={supportedIds}/><TeamSection/><ClosingSection/>
  </main><SiteFooter history={history} materials={materials} onClear={clearHistory}/><ChatAssistant messages={chat} busy={chatBusy} onAsk={ask}/></>;
}
createRoot(document.getElementById('root')!).render(<StrictMode><LanguageProvider><App/></LanguageProvider></StrictMode>);
