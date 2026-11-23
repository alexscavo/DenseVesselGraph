"""Check the saved viewer's image controls without loading models or a browser."""
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
VIEWERS = ROOT / 'docs/research/figures/interactive_3d_20261103'

HARNESS = r"""
const GLib = imports.gi.GLib;
function atob(s) {return Array.from(GLib.base64_decode(s), v => String.fromCharCode(v)).join('');}
function assert(ok, message) {if (!ok) throw new Error(message);}
const updates = [], boxes = [];
let plotted;
function control() {return {handlers:{}, addEventListener(event, handler) {this.handlers[event] = handler;}};}
const elements = {title:{}, sub:{}, tv:{}, thr:control(), controls:{
  querySelectorAll() {
    return plotted.map((trace, i) => {
      const box = control(); box.dataset = {i}; boxes.push(box); return box;
    });
  }
}};
const document = {body:{}, getElementById(id) {return elements[id];}};
function getComputedStyle() {return {color:'#000'};}
const Plotly = {
  newPlot(id, traces) {plotted = traces;},
  restyle(id, update, indices) {updates.push({update, indices});}
};
"""

CHECKS = r"""
const index = plotted.findIndex(trace => trace.name === 'Image');
const image = plotted[index];
assert(image.value.length === DATA.size ** 3, 'Image volume is incomplete');
assert(image.isomin >= 20 && image.isomin <= 250, 'Default image threshold is outside the slider range');
assert(image.isomin === image.isomax, 'Single Plotly surface is at the midpoint, not the displayed threshold');
for (const level of [60, 150, 240]) {
  elements.thr.handlers.change({target:{value:String(level)}});
  const last = updates[updates.length - 1];
  assert(last.indices[0] === index, 'Slider updates the wrong trace');
  assert(last.update.isomin === level && last.update.isomax === level, 'Slider must update both isosurface bounds');
}
boxes[index].handlers.change({target:{checked:true, dataset:{i:index}}});
assert(updates[updates.length - 1].update.visible === true, 'Image checkbox does not enable its trace');
print('PASS: ' + DATA.dataset + ' image default, threshold changes, and visibility toggle');
"""


class TestInteractivePredictionViewer(unittest.TestCase):
    @unittest.skipUnless(shutil.which('gjs'), 'gjs JavaScript interpreter is unavailable')
    def test_saved_image_controls(self):
        for dataset in ('SyntheticMRI', 'IXI', 'BRAVA'):
            with self.subTest(dataset=dataset):
                html = (VIEWERS / f'prediction_3d_{dataset}.html').read_text()
                script = re.search(r'<script>\s*(const DATA =.*?)</script>', html, re.S).group(1)
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / 'viewer.js'
                    path.write_text(HARNESS + script + CHECKS)
                    result = subprocess.run(['gjs', str(path)], capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_generator_matches_saved_pages(self):
        import ast
        tree = ast.parse((ROOT / 'scripts/interactive_3d_prediction_20261103.py').read_text())
        template = next(ast.literal_eval(n.value) for n in tree.body
                        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'TEMPLATE' for t in n.targets))
        for dataset in ('SyntheticMRI', 'IXI', 'BRAVA'):
            with self.subTest(dataset=dataset):
                html = (VIEWERS / f'prediction_3d_{dataset}.html').read_text()
                data_text = re.search(r'const DATA = (.*);\nconst N', html).group(1)
                data = json.loads(data_text)
                expected = template.replace('__TITLE__', f'{dataset} prediction 3D').replace('__DATA__', data_text)
                self.assertEqual(html, expected)
                self.assertTrue(20 <= data['image_threshold'] <= 250)


if __name__ == '__main__':
    unittest.main()
