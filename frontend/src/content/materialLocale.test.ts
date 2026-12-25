import { expect, it } from 'vitest';
import { englishMaterial, materialName } from './materialLocale';

const materialIds = [
  'plastic', 'paper', 'metal', 'cigarette_litter', 'battery', 'glass', 'organic', 'textile',
  'rubber', 'e_waste', 'composite_packaging', 'sanitary_waste', 'ceramic', 'wood', 'sharps',
  'chemical_container',
];

it('provides English names and complete handling guidance for all library material chips', () => {
  for (const id of materialIds) {
    const material = englishMaterial(id);
    expect(material?.name, id).toBeTruthy();
    expect(material?.description, id).toBeTruthy();
    expect(material?.do.length, id).toBeGreaterThan(0);
    expect(material?.avoid.length, id).toBeGreaterThan(0);
    expect(material?.caution, id).toBeTruthy();
    expect(material?.vn_tip, id).toBeTruthy();
    expect(material?.examples.length, id).toBeGreaterThan(0);
    expect(materialName(id, 'en'), id).toBe(material?.name);
  }
});
