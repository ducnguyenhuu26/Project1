// @vitest-environment jsdom
import { useState } from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen } from '@testing-library/react';
import type { Detection, Material, Scan } from '../types';

vi.mock('../lib/useReveal', () => ({ useReveal: () => ({ current: null }) }));
const languageState=vi.hoisted(()=>({language:'vi' as 'en'|'vi'}));
vi.mock('../lib/language', () => {
  const t=(viText:string,enText:string)=>languageState.language==='vi'?viText:enText;
  return {useLanguage:()=>({language:languageState.language,t})};
});
vi.mock('./RecommendationWizard', () => ({ RecommendationWizard: ({ session, onSessionChange, categoryId, source }: any) => <div data-testid="wizard">
  <span>{categoryId}:{source}:{session.confirmedObjectId}:{session.answers.condition}:{session.recommendation?.headline}</span>
  <button onClick={() => onSessionChange({ confirmedObjectId: 'plastic_bottle', answers: { condition: 'clean' }, recommendation: { status: 'complete', headline: 'Bottle advice' } })}>Complete item</button>
  <button onClick={() => onSessionChange({...session,answers:{condition:'damaged'},recommendation:null})}>Change answer</button>
</div> }));
import { ScanStudio } from './ScanStudio';

const materials: Material[] = ['plastic', 'textile', 'paper'].map(id => ({ id, name: id, ai_class: null, examples: [], do: [], avoid: [], caution: '', description: '', vn_tip: '' }));
const mediaDevicesDescriptor=Object.getOwnPropertyDescriptor(navigator,'mediaDevices');
const secureContextDescriptor=Object.getOwnPropertyDescriptor(window,'isSecureContext');
const detection = (id: string, category_id: string): Detection => ({ id, class_id: 0, category_id, label: category_id, material_id: category_id, confidence: .8, bbox_xyxy: [10, 10, 80, 80], origin: 'ai', status: 'detected', model_version: 'yolo26s' });
const scan = (detections: Detection[],warnings:string[]=[]): Scan => ({ mode: 'real', model_version: 'yolo26s', taxonomy_version: '1', supported_category_ids: ['plastic'], image_width: 200, image_height: 200, detections, summary: [], advice: [], warnings });
function Harness({detections, initial = 'det-a', mode = 'real', scanId = 'scan-1', warnings=[], onRegion = () => {}, onQuickDemo = () => {}, onChoose = () => {}}: { detections: Detection[]; initial?: string; mode?: string; scanId?: string; warnings?:string[]; onRegion?: (box:[number,number,number,number])=>void; onQuickDemo?: (id:string)=>void; onChoose?: (file:File)=>void }) {
  const [selected, setSelected] = useState<string | null>(initial);
  const [corrections, setCorrections] = useState<Record<string,string>>({});
  const [excluded, setExcluded] = useState<string[]>([]);
  return <ScanStudio file={null} preview="image.png" scan={{...scan(detections,warnings),mode}} scanContextKey={scanId} materials={materials} supportedIds={['plastic']} busy={false} error="" regionBusy={false} regionError="" onRegion={onRegion} onChoose={onChoose} onAnalyze={() => {}} onDemo={() => {}} onQuickDemo={onQuickDemo} onCorrect={(d,id) => {setCorrections(p => ({...p,[d.id]:id}));setSelected(d.id);}} onExclude={id => {setExcluded(p => [...p,id]);setSelected('manual');}} onSelect={setSelected} selected={selected} onManual={() => setSelected('manual')} active={[]} manual={[]} corrections={corrections} excluded={excluded}/>;
}
afterEach(()=>{
  cleanup();
  languageState.language='vi';
  vi.restoreAllMocks();
  if(mediaDevicesDescriptor)Object.defineProperty(navigator,'mediaDevices',mediaDevicesDescriptor);
  else Reflect.deleteProperty(navigator,'mediaDevices');
  if(secureContextDescriptor)Object.defineProperty(window,'isSecureContext',secureContextDescriptor);
  else Reflect.deleteProperty(window,'isSecureContext');
});
describe('per detection scan flow', () => {
  it('localizes the backend zero-detection warning without changing its Vietnamese text', () => {
    const warning='Không phát hiện được vật thể không có nghĩa là ảnh không chứa vật liệu đó, xin vui lòng khoanh vùng vật thể chưa được phát hiện. Nếu vẫn không được phát hiện, vui lòng tra cứu thủ công';
    const english='No detected objects does not mean the image contains no such material. Please draw a region around the missed object. If it is still not detected, look it up manually.';
    languageState.language='en';
    const view=render(<Harness detections={[]} warnings={[warning]}/>);
    expect(screen.getByText(english)).toBeTruthy();

    languageState.language='vi';
    view.rerender(<Harness detections={[]} warnings={[warning]}/>);
    expect(screen.getByText(warning)).toBeTruthy();
  });
  it('runs the chosen quick scenario through the provided API flow', () => {
    const onQuickDemo=vi.fn();
    render(<Harness detections={[]} onQuickDemo={onQuickDemo}/>);
    fireEvent.click(screen.getByRole('button',{name:/Nhiều vật thể/}));
    expect(onQuickDemo).toHaveBeenCalledWith('mixed');
  });
  it('replays the result reveal without duplicating the image or detection overlay', () => {
    render(<Harness detections={[detection('det-a','plastic')]}/>);
    fireEvent.click(screen.getByRole('button',{name:'Xem lại màn quét'}));
    fireEvent.click(screen.getByRole('button',{name:'Xem lại màn quét'}));
    expect(screen.getAllByRole('img',{name:/Ảnh cần phân loại/})).toHaveLength(1);
    expect(screen.getAllByRole('img',{name:'1 bounding box từ API'})).toHaveLength(1);
  });
  it('selects two identical classes independently by card and keyboard box', () => {
    render(<Harness detections={[detection('det-a','plastic'), detection('det-b','plastic')]}/>);
    fireEvent.click(screen.getByText('Complete item'));
    expect(screen.getByTestId('wizard').textContent).toContain('Bottle advice');
    fireEvent.click(screen.getByRole('button', {name:'Chọn vật thể 2: plastic'}));
    expect(screen.getByTestId('wizard').textContent).not.toContain('Bottle advice');
    fireEvent.keyDown(screen.getByRole('button', {name:'plastic, vật thể 1'}), {key:'Enter'});
    expect(screen.getByTestId('wizard').textContent).toContain('Bottle advice');
  });
  it('corrects and excludes only the target detection', () => {
    render(<Harness detections={[detection('det-a','textile'), detection('det-b','plastic')]}/>);
    fireEvent.change(screen.getByLabelText('Sửa nhãn vật thể 1'), {target:{value:'paper'}});
    expect(screen.getByTestId('wizard').textContent).toContain('paper:corrected');
    fireEvent.click(screen.getByRole('button', {name:'Chọn vật thể 2: plastic'}));
    expect(screen.getByTestId('wizard').textContent).toContain('plastic:detected');
    fireEvent.click(screen.getByLabelText('Loại bỏ vật thể 2'));
    expect(screen.queryByRole('button', {name:'Chọn vật thể 2: plastic'})).toBeNull();
  });
  it('opens manual lookup with zero detections', () => {
    render(<Harness detections={[]} initial="manual"/>);
    expect(screen.getByTestId('wizard').textContent).toContain(':manual:');
    expect(screen.queryByText('Không tìm thấy / tra cứu toàn bộ')).toBeNull();
    expect(screen.queryByText('THÊM NHÓM VẬT LIỆU THỦ CÔNG')).toBeNull();
  });
  it('invalidates only the changed item and keeps demo visibly illustrative', () => {
    render(<Harness detections={[detection('det-a','plastic'),detection('det-b','plastic')]} mode="demo"/>);
    expect(screen.getAllByText(/DEMO · ẢNH MẪU|ẢNH MẪU · DEMO/).length).toBeGreaterThan(0);
    fireEvent.click(screen.getByText('Complete item'));
    fireEvent.click(screen.getByRole('button',{name:'Chọn vật thể 2: plastic'}));
    fireEvent.click(screen.getByText('Complete item'));
    fireEvent.click(screen.getByText('Change answer'));
    expect(screen.getByTestId('wizard').textContent).not.toContain('Bottle advice');
    fireEvent.click(screen.getByRole('button',{name:'Chọn vật thể 1: plastic'}));
    expect(screen.getByTestId('wizard').textContent).toContain('Bottle advice');
  });
  it('never carries a completed item into a new scan with reused detection IDs', () => {
    const detections=[detection('det-a','plastic')];
    const view=render(<Harness detections={detections}/>);
    fireEvent.click(screen.getByText('Complete item'));
    expect(screen.getByTestId('wizard').textContent).toContain('Bottle advice');
    view.rerender(<Harness detections={detections} scanId="scan-2"/>);
    expect(screen.getByTestId('wizard').textContent).not.toContain('Bottle advice');
  });
  it('keeps the manual session scoped to the current scan',()=>{
    const view=render(<Harness detections={[]} initial="manual" scanId="scan-1"/>);
    fireEvent.click(screen.getByText('Complete item'));
    expect(screen.getByTestId('wizard').textContent).toContain('Bottle advice');
    view.rerender(<Harness detections={[]} initial="manual" scanId="scan-2"/>);
    expect(screen.getByTestId('wizard').textContent).not.toContain('Bottle advice');
  });
  it('shows the corrected class while retaining the original YOLO label',()=>{
    render(<Harness detections={[detection('det-a','textile')]}/>);
    fireEvent.change(screen.getByLabelText('Sửa nhãn vật thể 1'),{target:{value:'paper'}});
    expect(screen.getByRole('button',{name:'Chọn vật thể 1: paper'})).toBeTruthy();
    expect(screen.getByText('paper')).toBeTruthy();
    expect(screen.getByText('Đã sửa nhãn · YOLO gợi ý: textile')).toBeTruthy();
  });
  it('submits the exact drawn image region for a second detection pass', () => {
    const onRegion=vi.fn();
    render(<Harness detections={[]} initial="manual" onRegion={onRegion}/>);
    fireEvent.click(screen.getByText('Khoanh vật thể bị bỏ sót'));
    const overlay=screen.getByRole('img',{name:'Kéo để khoanh vùng vật thể bị bỏ sót'});
    vi.spyOn(overlay,'getBoundingClientRect').mockReturnValue({left:0,top:0,width:200,height:200} as DOMRect);
    fireEvent.pointerDown(overlay,{clientX:20,clientY:30,pointerId:1});
    fireEvent.pointerMove(overlay,{clientX:100,clientY:130,pointerId:1});
    fireEvent.pointerUp(overlay,{clientX:100,clientY:130,pointerId:1});
    expect(onRegion).toHaveBeenCalledWith([20,30,100,130]);
  });
  it('accepts an image pasted via window paste event', () => {
    const onChoose = vi.fn();
    render(<Harness detections={[]} onChoose={onChoose}/>);
    const pastedFile = new File(['png-bytes'], 'image.png', { type: 'image/png' });
    const pasteEvent = new Event('paste', { bubbles: true, cancelable: true }) as ClipboardEvent;
    Object.defineProperty(pasteEvent, 'clipboardData', {
      value: {
        items: [{ kind: 'file', type: 'image/png', getAsFile: () => pastedFile }],
        files: [pastedFile],
      },
    });
    window.dispatchEvent(pasteEvent);
    expect(onChoose).toHaveBeenCalledTimes(1);
    const arg = onChoose.mock.calls[0][0] as File;
    expect(arg).toBeInstanceOf(File);
    expect(arg.type).toBe('image/png');
    expect(arg.name).toMatch(/^clipboard-\d+\.png$/);
  });
  it('ignores non-image paste events without invoking onChoose', () => {
    const onChoose = vi.fn();
    render(<Harness detections={[]} onChoose={onChoose}/>);
    const pasteEvent = new Event('paste', { bubbles: true, cancelable: true }) as ClipboardEvent;
    Object.defineProperty(pasteEvent, 'clipboardData', {
      value: {
        items: [{ kind: 'string', type: 'text/plain', getAsFile: () => null }],
        files: [],
      },
    });
    window.dispatchEvent(pasteEvent);
    expect(onChoose).not.toHaveBeenCalled();
  });
  it('captures a JPEG and sends it through the normal image selection handler', async () => {
    const onChoose=vi.fn();
    const stop=vi.fn();
    const track=Object.create(null) as MediaStreamTrack;
    track.stop=stop;
    const stream=Object.create(null) as MediaStream;
    stream.getTracks=()=>[track];
    const getUserMedia=vi.fn().mockResolvedValue(stream);
    Object.defineProperty(navigator,'mediaDevices',{configurable:true,value:{getUserMedia}});
    Object.defineProperty(window,'isSecureContext',{configurable:true,value:true});
    const context=Object.create(null) as CanvasRenderingContext2D;
    context.drawImage=vi.fn();
    vi.spyOn(HTMLCanvasElement.prototype,'getContext').mockReturnValue(context);
    vi.spyOn(HTMLCanvasElement.prototype,'toBlob').mockImplementation(callback=>callback(new Blob(['jpeg-data'],{type:'image/jpeg'})));
    render(<Harness detections={[]} onChoose={onChoose}/>);

    fireEvent.click(screen.getByRole('button',{name:'Chụp ảnh'}));
    const video=await screen.findByLabelText('Xem trước camera') as HTMLVideoElement;
    Object.defineProperties(video,{videoWidth:{configurable:true,value:640},videoHeight:{configurable:true,value:480}});
    expect(getUserMedia).toHaveBeenCalledWith({video:{facingMode:'environment'}});
    fireEvent.loadedMetadata(video);
    fireEvent.click(screen.getByRole('button',{name:'Chụp'}));

    expect(onChoose).toHaveBeenCalledTimes(1);
    const captured=onChoose.mock.calls[0][0] as File;
    expect(captured).toBeInstanceOf(File);
    expect(captured.type).toBe('image/jpeg');
    expect(captured.name).toMatch(/^camera-\d+\.jpg$/);
    expect(stop).toHaveBeenCalledTimes(1);
    expect(screen.queryByRole('dialog')).toBeNull();
  });
  it('stops camera tracks when the preview is canceled or the component unmounts', async () => {
    const stop=vi.fn();
    const track=Object.create(null) as MediaStreamTrack;
    track.stop=stop;
    const stream=Object.create(null) as MediaStream;
    stream.getTracks=()=>[track];
    Object.defineProperty(navigator,'mediaDevices',{configurable:true,value:{getUserMedia:vi.fn().mockResolvedValue(stream)}});
    Object.defineProperty(window,'isSecureContext',{configurable:true,value:true});
    const view=render(<Harness detections={[]} />);

    fireEvent.click(screen.getByRole('button',{name:'Chụp ảnh'}));
    await screen.findByLabelText('Xem trước camera');
    fireEvent.click(screen.getByRole('button',{name:'Hủy'}));
    expect(stop).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole('button',{name:'Chụp ảnh'}));
    await screen.findByLabelText('Xem trước camera');
    view.unmount();
    expect(stop).toHaveBeenCalledTimes(2);
  });
  it('shows a localized permission error when camera access is denied', async () => {
    const error=Object.assign(new Error('permission denied'),{name:'NotAllowedError'});
    Object.defineProperty(navigator,'mediaDevices',{configurable:true,value:{getUserMedia:vi.fn().mockRejectedValue(error)}});
    Object.defineProperty(window,'isSecureContext',{configurable:true,value:true});
    render(<Harness detections={[]} />);

    fireEvent.click(screen.getByRole('button',{name:'Chụp ảnh'}));
    expect((await screen.findByRole('alert')).textContent).toContain('Quyền truy cập camera bị từ chối');
  });
  it('falls back to the device camera file picker when getUserMedia is unavailable', () => {
    const onChoose=vi.fn();
    Object.defineProperty(navigator,'mediaDevices',{configurable:true,value:{}});
    render(<Harness detections={[]} onChoose={onChoose}/>);
    const chooseInput=document.querySelector<HTMLInputElement>('input[accept="image/jpeg,image/png,image/webp"]');
    const cameraInput=document.querySelector<HTMLInputElement>('input[accept="image/*"][capture="environment"]');
    expect(chooseInput).not.toBeNull();
    expect(cameraInput).not.toBeNull();
    expect(chooseInput!.hasAttribute('capture')).toBe(false);
    const chooseClick=vi.spyOn(chooseInput!,'click');
    const click=vi.spyOn(cameraInput!,'click');

    fireEvent.click(screen.getByRole('button',{name:'Chọn ảnh từ thiết bị'}));
    expect(chooseClick).toHaveBeenCalledOnce();
    expect(click).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button',{name:'Chụp ảnh'}));
    expect(click).toHaveBeenCalledOnce();
    const image=new File(['photo'],'fallback.jpg',{type:'image/jpeg'});
    fireEvent.change(cameraInput!,{target:{files:[image]}});
    expect(onChoose).toHaveBeenCalledWith(image);
  });
});
