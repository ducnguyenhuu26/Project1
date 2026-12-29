// @vitest-environment jsdom
import { useState } from 'react';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react';
import type { Detection, Material, QuickCard, Scan } from '../types';

const mockPostQuickAdvice = vi.fn((..._args: unknown[]) => new Promise(() => {}));
vi.mock('../lib/api', () => ({ postQuickAdvice: (...args: unknown[]) => mockPostQuickAdvice(...args) }));
vi.mock('../lib/useReveal', () => ({ useReveal: () => ({ current: null }) }));
vi.mock('../lib/language', () => ({ useLanguage: () => ({ language: 'vi' as const, t: (viText: string) => viText }) }));
vi.mock('./RecommendationWizard', () => ({ RecommendationWizard: ({ session, onSessionChange, categoryId, source }: any) => <div data-testid="wizard">
  <span>{categoryId}:{source}:{session.confirmedObjectId}:{session.answers.condition}:{session.recommendation?.headline}</span>
  <button onClick={() => onSessionChange({ confirmedObjectId: 'plastic_bottle', answers: { condition: 'clean' }, recommendation: { status: 'complete', headline: 'Bottle advice' } })}>Complete item</button>
  <button onClick={() => onSessionChange({...session,answers:{condition:'damaged'},recommendation:null})}>Change answer</button>
</div> }));
import { ScanStudio } from './ScanStudio';

const materials: Material[] = ['plastic', 'textile', 'paper', 'organic', 'metal', 'battery'].map(id => ({ id, name: id, ai_class: null, examples: [], do: [], avoid: [], caution: '', description: '', vn_tip: '' }));
const detection = (id: string, category_id: string): Detection => ({ id, class_id: 0, category_id, label: category_id, material_id: category_id, confidence: .8, bbox_xyxy: [10, 10, 80, 80], origin: 'ai', status: 'detected', model_version: 'yolo26s' });
const scan = (detections: Detection[]): Scan => ({ mode: 'real', model_version: 'yolo26s', taxonomy_version: '1', supported_category_ids: ['plastic'], image_width: 200, image_height: 200, detections, summary: [], advice: [], warnings: [] });
function Harness({detections, initial = 'det-a', mode = 'real', scanId = 'scan-1', onRegion = () => {}, onQuickDemo = () => {}, onChoose = () => {}}: { detections: Detection[]; initial?: string; mode?: string; scanId?: string; onRegion?: (box:[number,number,number,number])=>void; onQuickDemo?: (id:string)=>void; onChoose?: (file:File)=>void }) {
  const [selected, setSelected] = useState<string | null>(initial);
  const [corrections, setCorrections] = useState<Record<string,string>>({});
  const [excluded, setExcluded] = useState<string[]>([]);
  return <ScanStudio file={null} preview="image.png" scan={{...scan(detections),mode}} scanContextKey={scanId} materials={materials} supportedIds={['plastic']} busy={false} error="" regionBusy={false} regionError="" onRegion={onRegion} onChoose={onChoose} onAnalyze={() => {}} onDemo={() => {}} onQuickDemo={onQuickDemo} onCorrect={(d,id) => {setCorrections(p => ({...p,[d.id]:id}));setSelected(d.id);}} onExclude={id => {setExcluded(p => [...p,id]);setSelected('manual');}} onSelect={setSelected} selected={selected} onManual={() => setSelected('manual')} active={[]} manual={[]} corrections={corrections} excluded={excluded}/>;
}
afterEach(cleanup);
describe('per detection scan flow', () => {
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
  it('shows both original YOLO category and CLIP override target in the trace note',()=>{
    const overridden: Detection = {
      ...detection('det-o', 'plastic'),
      yolo_category_id: 'paper',
      label: 'Nhựa',
      stage2_override: true,
    };
    render(<Harness detections={[overridden]} initial="det-o"/>);
    expect(screen.getByText(/YOLO gợi ý: paper \(paper\) → CLIP tự sửa sang: Nhựa \(plastic\)/)).toBeTruthy();
  });
  it('surfaces inline hazardous cross_class_hint button on unknown card and updates card & trace when clicked', async () => {
    mockPostQuickAdvice.mockReset();
    const baseCard: QuickCard = {
      mode: 'coarse_fallback', match_status: 'unknown_object', object_id: null,
      object_name: 'Chưa xác định (nghi Kim loại)', category_id: 'metal', stream_id: 'unknown',
      stream_label: 'Chưa xác định', bin_label: 'CHƯA XÁC ĐỊNH · CẦN KIỂM TRA',
      bin_color: '#64748b', tone: 'neutral', priority: 4, headline: 'Cần kiểm tra',
      primary_advice: 'Kiểm tra lại', do_now: ['Chọn món'], avoid_now: ['Không đoán bừa'],
      cautions: [], quick_chips: [], answers: {}, why: null, next_step: null, sources: [],
    };
    const batteryCard: QuickCard = {
      ...baseCard, mode: 'kb_object', match_status: 'matched', object_id: 'battery_aa',
      object_name: 'Pin tiểu, pin sạc rời', category_id: 'battery', stream_id: 'hazardous',
      stream_label: 'Nguy hại', bin_label: 'NGUY HẠI · THU GOM RIÊNG', bin_color: '#b42318',
      tone: 'danger', priority: 1, headline: 'Thu gom riêng chất thải nguy hại',
    };
    mockPostQuickAdvice.mockResolvedValueOnce(batteryCard);
    const det: Detection = {
      ...detection('det-b', 'metal'),
      yolo_category_id: 'metal',
      confidence: 0.72,
      item_name_vi: 'Chưa xác định (nghi Kim loại)',
      match_status: 'unknown_object',
      quick_card: baseCard,
      cross_class_hint: {
        object_id: 'battery_aa', name_vi: 'Pin tiểu, pin sạc rời',
        category_id: 'battery', raw_similarity: 0.34, is_hazardous: true,
      },
    };
    render(<Harness detections={[det]} initial="det-b"/>);
    expect(screen.getByText(/01 · Chưa xác định/)).toBeTruthy();
    const hintBtn = screen.getByRole('button', { name: /Cảnh báo ngoài nhóm:\s*Đổi sang Pin tiểu, pin sạc rời/ });
    expect(hintBtn.className).toContain('is-hazard');
    fireEvent.click(hintBtn);
    await waitFor(() => {
      expect(mockPostQuickAdvice).toHaveBeenCalledWith({
        object_id: 'battery_aa',
        category_id: 'battery',
        answers: {},
        match_status: 'matched',
        source: 'corrected',
        detected_category_id: 'metal',
      });
      expect(screen.getByText(/01 · Pin tiểu, pin sạc rời 72%/)).toBeTruthy();
      expect(screen.getByText('Đã xác nhận gợi ý CLIP · YOLO gợi ý: metal')).toBeTruthy();
      expect(screen.getAllByText('NGUY HẠI · THU GOM RIÊNG').length).toBeGreaterThanOrEqual(1);
      expect((screen.getByLabelText('Sửa nhãn vật thể 1') as HTMLSelectElement).value).toBe('battery');
      expect(screen.queryByRole('button', { name: /Cảnh báo ngoài nhóm:\s*Đổi sang Pin tiểu, pin sạc rời/ })).toBeNull();
      expect(screen.getAllByText(/Xác nhận gợi ý CLIP: Pin tiểu, pin sạc rời \(battery\)/).length).toBe(2);
    });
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
});
