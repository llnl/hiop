#!/usr/bin/env python3
"""Copy local HiOp Python sources and add small tracing hooks to the COPY only."""
import argparse
import hashlib
import shutil
from pathlib import Path


def replace_once(text, old, new, label):
    if text.count(old) != 1:
        raise ValueError(f'{label}: expected one exact anchor, found {text.count(old)}: {old!r}')
    return text.replace(old, new, 1)


def instrument_driver(s):
    s = replace_once(s, 'if __name__ == "__main__":\n',
        'if __name__ == "__main__":\n  import os\n  from bo_trace import BOTrace\n  _trace_start = time.perf_counter()\n', 'driver main')
    s = replace_once(s, '  y_train = problem.evaluate(x_train)\n',
        '  y_train = problem.evaluate(x_train)\n  _trace = BOTrace(args, problem, x_train, y_train, _trace_start)\n', 'initial samples')
    s = replace_once(s, '  bo = BOAlgorithm(problem, gp_model, x_train, y_train, options=options)\n  bo.optimize()\n',
        '  if BnB and os.environ["BO_BNB_SELECTION"] == "direct":\n'
        '    options["bnb_batch_method"] = "kmeans"  # batch_size=1 uses BnB minimizer directly\n'
        '  bo = BOAlgorithm(problem, gp_model, x_train, y_train, options=options)\n'
        '  _trace.optimize(bo)\n', 'BO construction')
    return s


def instrument_bo(s):
    # The recorder is attached only to the master BO object, not worker tasks.
    s = replace_once(s, '        best_xopt = bnb.optimize()\n',
        '        best_xopt = bnb.optimize()\n'
        '        if hasattr(self, "_trajectory_trace"):\n'
        '          self._trajectory_trace.bnb(i+1, bnb)\n', 'BnB solve')
    s = replace_once(s, '        self.bo_stop_tol = 0.01\n',
        '        self.bo_stop_tol = float(os.environ.get("BO_STOP_TOL", "0.01")) if hasattr(self, "_trajectory_trace") else 0.01\n', 'early stopping')
    s = replace_once(s, '            if (incumbent_gap <= self.bo_stop_tol and global_lcb_gap <= self.bo_stop_tol):\n',
        '            if (incumbent_gap <= self.bo_stop_tol and global_lcb_gap <= self.bo_stop_tol):\n'
        '              if hasattr(self, "_trajectory_trace"):\n'
        '                self._trajectory_trace.stopped(i+1)\n', 'stop reason')
    s = replace_once(s, '      y_new = np.asarray(self.obj_evaluator.run(self.prob.evaluate, x_eval))\n',
        '      y_new = np.asarray(self.obj_evaluator.run(self.prob.evaluate, x_eval))\n'
        '      if hasattr(self, "_trajectory_trace"):\n'
        '        self._trajectory_trace.record(i+1, x_eval, y_new)\n', 'objective evaluations')
    return s


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('repo', type=Path)
    p.add_argument('driver', type=Path)
    p.add_argument('dest', type=Path)
    a = p.parse_args()
    pkg = a.repo / 'src/hiopbbpy'
    bo = pkg / 'opt/boalgorithm.py'
    # Validate both transformed files before writing the campaign copy.
    driver_text = instrument_driver(a.driver.read_text(encoding='utf-8'))
    bo_text = instrument_bo(bo.read_text(encoding='utf-8'))
    compile(driver_text, str(a.driver), 'exec')
    compile(bo_text, str(bo), 'exec')
    a.dest.mkdir(parents=True, exist_ok=False)
    shutil.copytree(pkg, a.dest/'hiopbbpy', ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.git'))
    (a.dest/'hiopbbpy/opt/boalgorithm.py').write_text(bo_text, encoding='utf-8')
    (a.dest/a.driver.name).write_text(driver_text, encoding='utf-8')
    shutil.copy2(Path(__file__).with_name('bo_trace.py'), a.dest/'bo_trace.py')
    with (a.dest/'source_sha256.txt').open('w', encoding='utf-8') as f:
        for file in sorted(a.dest.rglob('*')):
            if file.is_file() and file.name != 'source_sha256.txt':
                f.write(f'{hashlib.sha256(file.read_bytes()).hexdigest()}  {file.relative_to(a.dest)}\n')
    print(f'Instrumented source snapshot: {a.dest}')


if __name__ == '__main__':
    main()
