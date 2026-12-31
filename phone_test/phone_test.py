"""Speed, memory, five minutes of steady use, and accuracy of the models on an Android phone, over a USB cable.

    python phone_test.py check       one person: do the phone and the computer give the same scores?
    python phone_test.py speed       time and peak memory with 1 and 4 threads (LiteCariesNet also with 2)
    python phone_test.py steady      five minutes without a pause, with battery temperature
    python phone_test.py accuracy    all photographs of the locked test, LiteCariesNet only

Options: --only litecariesnet yolo11n (models), --again (start over).
Finished work is kept in the folder "progress": after an interruption, start the same command again.
Nothing is installed on the phone; files go to /data/local/tmp/litecariesnet. See README.md for the preparation.
"""

import argparse
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PHONE_FOLDER = "/data/local/tmp/litecariesnet"
PROGRAM = "benchmark_model"             # Google's TensorFlow Lite test program for 64-bit Android
PROPOSED = "litecariesnet"
WARMUP_RUNS, TIMED_RUNS = 20, 100
STEADY_MINUTES, STEADY_BLOCK = 5, 50    # each point of the steady test is the average of 50 runs in a row
REST_AFTER_SPEED, REST_AFTER_STEADY = 20, 180          # seconds, to let the phone cool
PHOTOS_PER_GROUP = 60


# ---- Talking to the phone --------------------------------------------------------------------
def find_adb():
    adb = shutil.which("adb") or next(iter(glob.glob(os.path.join(HERE, "platform-tools", "adb*"))), None)
    if not adb:
        raise SystemExit("adb was not found. Put Google's platform-tools folder beside this file.")
    return adb


def adb(*arguments, must_work=True):
    result = subprocess.run([find_adb(), *arguments], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if must_work and result.returncode:
        raise SystemExit("adb " + " ".join(arguments) + "\n" + result.stderr)
    return result.stdout + result.stderr


def shell(command, must_work=True):
    return adb("shell", command, must_work=must_work)


def still_connected():
    return adb("get-state", must_work=False).strip() == "device"


def stop_if_lost():
    if not still_connected():
        raise SystemExit("The phone is no longer connected. Plug it in and run the same command again; it goes on from here.")


def describe_phone():
    """Model, processor, cores, memory and Android version. No serial number is written to any file."""
    devices = [line.split("\t") for line in adb("devices").replace("\r", "").split("\n") if "\t" in line]
    if len(devices) != 1 or devices[0][1].strip() != "device":
        raise SystemExit("Connect exactly one phone and accept the question about USB debugging on it.")

    def value(name):
        return shell("getprop " + name).strip()

    memory = re.search(r"MemTotal:\s+(\d+)", shell("cat /proc/meminfo"))
    base, cores = "/sys/devices/system/cpu/cpufreq", []
    for policy in re.findall(r"policy\d+", shell(f"ls {base}", must_work=False)):
        members = shell(f"cat {base}/{policy}/related_cpus", must_work=False).split()
        speed = shell(f"cat {base}/{policy}/cpuinfo_max_freq", must_work=False).strip()
        if members and all(m.isdigit() for m in members) and speed.isdigit():
            cores.append(f"{len(members)} x {int(speed) / 1e6:.2f} GHz")
    phone = dict(maker=value("ro.product.manufacturer"), model=value("ro.product.model"), instruction_set=value("ro.product.cpu.abi"),
                 chip=(value("ro.soc.manufacturer") + " " + (value("ro.soc.model") or value("ro.board.platform"))).strip(),
                 cores=cores, android=value("ro.build.version.release"),
                 memory_gb=round(int(memory[1]) * 1024 / 1e9, 1) if memory else None,
                 airplane_mode=shell("settings get global airplane_mode_on").strip() == "1")
    if "arm64" not in phone["instruction_set"]:
        raise SystemExit("This phone runs 32-bit Android; the test program is for 64-bit.")
    if not phone["airplane_mode"]:
        print("Turn on airplane mode, so that the test shows that no internet is needed.")
    if re.search(r"\b1\b", shell("settings get global low_power", must_work=False)):
        print("Power saving is on. Switch it off and start again, because it makes the phone slower.")
    return phone


def battery_temperature():
    found = re.search(r"temperature:\s*(\d+)", shell("dumpsys battery"))
    return int(found[1]) / 10 if found else None


def copy_models(models):
    shell(f"rm -rf {PHONE_FOLDER}/in {PHONE_FOLDER}/out; mkdir -p {PHONE_FOLDER}")
    adb("push", PROGRAM, PHONE_FOLDER + "/")
    shell(f"chmod +x {PHONE_FOLDER}/{PROGRAM}")
    for model in models:
        adb("push", model["file"], PHONE_FOLDER + "/")


def run_program(model, options):
    command = f"cd {PHONE_FOLDER} && ./{PROGRAM} --graph={os.path.basename(model['file'])} --use_xnnpack=true {options} 2>&1"
    return shell(command, must_work=False)


def average_ms(output):
    found = re.search(r"Inference \(avg\):\s*([\d.e+]+)", output)
    return round(float(found[1]) / 1e3, 1) if found else None


# ---- Progress that survives an interruption --------------------------------------------------
class Progress:
    """Finished results of one step, kept apart for every phone and model file."""

    def __init__(self, step, phone, again):
        os.makedirs("progress", exist_ok=True)
        self.path = os.path.join("progress", f"{step}_{safe_name(phone['model'])}.json")
        if again and os.path.exists(self.path):
            os.replace(self.path, self.path[:-5] + time.strftime("_old_%Y%m%d_%H%M%S.json"))
        self.done = {}
        if os.path.exists(self.path):
            with open(self.path, encoding="utf-8") as handle:
                self.done = json.load(handle)

    def save(self, key=None, value=None):
        if key is not None:
            self.done[key] = value
        with open(self.path + ".new", "w", encoding="utf-8") as handle:
            json.dump(self.done, handle)
        os.replace(self.path + ".new", self.path)


def safe_name(text):
    return re.sub(r"[^A-Za-z0-9]+", "-", text)


def file_key(model):
    with open(model["file"], "rb") as handle:
        return f"{model['name']}_{hashlib.sha1(handle.read()).hexdigest()[:8]}"


# ---- The tests -------------------------------------------------------------------------------
def test_speed(models, phone, progress):
    jobs = [(m, threads) for m in models for threads in ((1, 2, 4) if m["name"] == PROPOSED else (1, 4))]
    results = []
    for number, (model, threads) in enumerate(jobs, 1):
        key = f"{file_key(model)}_{threads}"
        if key in progress.done:
            results.append(progress.done[key])
            continue
        output = run_program(model, f"--num_threads={threads} --warmup_runs={WARMUP_RUNS} --num_runs={TIMED_RUNS} "
                                    "--report_peak_memory_footprint=true")
        with open(f"log_{safe_name(phone['model'])}_{model['name']}_{threads}.txt", "w", encoding="utf-8") as log:
            log.write(output)
        if average_ms(output) is None:
            stop_if_lost()
            print("  no time found for", model["name"], "- read the log file")
            continue
        timing = output[output.rfind("count="):]
        runs, slowest = re.search(r"count=(\d+)", timing), re.search(r"p95=(\d+)", timing)
        memory = re.search(r"Overall peak memory footprint \(MB\)[^:]*:\s*([\d.]+)", output)
        result = dict(model=model["name"], threads=threads, runs=int(runs[1]) if runs else None,
                      ms=average_ms(output), ms_slowest_5_percent=int(slowest[1]) / 1e3 if slowest else None,
                      peak_memory_mb=float(memory[1]) if memory else None,
                      file_mb=round(os.path.getsize(model["file"]) / 1e6, 2), battery_c=battery_temperature())
        print(f"  {number} of {len(jobs)}:", result, flush=True)
        results.append(result)
        progress.save(key, result)
        if number < len(jobs):
            time.sleep(REST_AFTER_SPEED)
    return results


def test_steady(models, phone, progress):
    models, results = [m for m in models if m["steady_use"]], []
    for number, model in enumerate(models, 1):
        key = file_key(model)
        if key in progress.done:
            results.append(progress.done[key])
            continue
        print(f"file {number} of {len(models)}: {model['name']}", flush=True)
        series, started = [], time.time()
        while time.time() - started < STEADY_MINUTES * 60:
            ms = average_ms(run_program(model, f"--num_threads=4 --warmup_runs=0 --num_runs={STEADY_BLOCK}"))
            if ms is None:
                stop_if_lost()
                raise SystemExit("the test program gave no time")
            series.append((round(time.time() - started), ms, battery_temperature()))
            print("  second {}: {} ms, battery {} C".format(*series[-1]), flush=True)
        results.append(dict(model=model["name"], series=series))
        progress.save(key, results[-1])
        if number < len(models):
            time.sleep(REST_AFTER_STEADY)
    return results


def read_answer(model, path, anchors):
    """Detections from the file that the test program wrote on the phone."""
    import numpy as np
    from detections import detections
    values = np.fromfile(path, "float32")
    if len(values) != model["score_values"] + model["box_values"]:
        return None
    scores = values[model["score_start"]:model["score_start"] + model["score_values"]]
    numbers = values[model["box_start"]:model["box_start"] + model["box_values"]]
    scores, boxes = detections(scores, numbers, model["cells"], anchors)
    return [[float(s) for s in scores], [[float(v) for v in b] for b in boxes]]


def run_group(model, group, numbers, found, anchors):
    """Run one group of photographs on the phone, and read the answers. A photograph without an answer is tried twice."""
    options = (f"--graph={os.path.basename(model['file'])} --use_xnnpack=true --num_threads=4 --warmup_runs=0 --num_runs=1 "
               f"--input_layer={model['input']} --input_layer_shape=1,3,480,640 "
               f"--input_layer_value_files={model['input']}:in/$i.bin --output_filepath=out/$i.bin")
    waiting = list(group)
    for _ in range(2):
        if not waiting:
            return
        names = " ".join(str(numbers[p]) for p in waiting)
        shell(f"cd {PHONE_FOLDER} && for i in {names}; do ./{PROGRAM} {options} > last.txt 2>&1 || cat last.txt; done", must_work=False)
        there = set(re.findall(r"(\d+)\.bin", shell(f"ls {PHONE_FOLDER}/out", must_work=False)))
        ready = [p for p in waiting if str(numbers[p]) in there]
        if ready:
            adb("pull", *[f"{PHONE_FOLDER}/out/{numbers[p]}.bin" for p in ready], "group")
        for photo in ready:
            path = os.path.join("group", f"{numbers[photo]}.bin")
            answer = read_answer(model, path, anchors)
            os.remove(path)
            if answer is not None:
                found[photo] = answer
        shell(f"rm -f {PHONE_FOLDER}/out/*", must_work=False)
        waiting = [p for p in waiting if p not in found]
    if waiting:
        stop_if_lost()
        raise SystemExit(f"no whole answer for {waiting[0]}:\n" + shell(f"cat {PHONE_FOLDER}/last.txt", must_work=False)[-1500:])


def test_accuracy(models, phone, progress, people):
    """mAP50 and answers per person from the phone's own output, beside the scores of the same file on the computer."""
    import numpy as np
    from detections import answer, count_answers, map50, person_score, prepare_photo
    with open("expected.json", encoding="utf-8") as handle:
        expected = json.load(handle)
    photos = [p["file"] for person in people.values() for p in person["photographs"]]
    numbers, results = {photo: k for k, photo in enumerate(photos)}, []
    for model in models:
        found = progress.done.setdefault(file_key(model), {})
        anchors = np.load(model["anchors"]) if model["anchors"] else None
        waiting = [p for p in photos if p not in found]
        for start in range(0, len(waiting), PHOTOS_PER_GROUP):
            group = waiting[start:start + PHOTOS_PER_GROUP]
            shutil.rmtree("group", ignore_errors=True)
            os.makedirs("group")
            shell(f"rm -rf {PHONE_FOLDER}/in {PHONE_FOLDER}/out; mkdir -p {PHONE_FOLDER}/in {PHONE_FOLDER}/out")
            files = [os.path.join("group", f"{numbers[p]}.bin") for p in group]
            for photo, path in zip(group, files):
                prepare_photo(os.path.join("photographs", photo)).tofile(path)
            adb("push", *files, PHONE_FOLDER + "/in/")
            run_group(model, group, numbers, found, anchors)
            progress.save()
            print(f"  {model['name']}: {start + len(group)} of {len(waiting)} photographs", flush=True)
        shutil.rmtree("group", ignore_errors=True)

        scores = [person_score([found[p["file"]][0] for p in person["photographs"]]) for person in people.values()]
        answers = [answer(s, model["cutoff_low"], model["cutoff_high"]) for s in scores]
        difference = max(abs(a - b) for p in photos for a, b in zip((found[p][0] + [0.0] * 3)[:3], expected[model["name"]][p]))
        results.append(dict(
            model=model["name"], people=len(people), photographs=len(photos),
            map50_phone=map50({p: (np.array(found[p][0], "float32"), np.array(found[p][1]).reshape(-1, 4)) for p in photos},
                              {p["file"]: p["boxes"] for person in people.values() for p in person["photographs"]}),
            map50_computer_all_photographs=model["map50_locked"], largest_score_difference=difference,
            answers=count_answers(answers, [person["caries"] for person in people.values()])))
        print(results[-1])
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("check", "speed", "steady", "accuracy"))
    parser.add_argument("--only", nargs="+", help="names of models")
    parser.add_argument("--again", action="store_true", help="start this step over; the old results are kept")
    arguments = parser.parse_args()
    os.chdir(HERE)
    if not os.path.exists(PROGRAM):
        raise SystemExit("The file benchmark_model is missing, see README.md.")
    with open("models.json", encoding="utf-8") as handle:
        models = json.load(handle)
    names = arguments.only or ([PROPOSED] if arguments.step in ("check", "accuracy") else [m["name"] for m in models])
    models = [m for m in models if m["name"] in names]
    phone = describe_phone()
    print(phone)
    copy_models(models)
    progress = Progress(arguments.step, phone, arguments.again)
    if arguments.step == "speed":
        results = test_speed(models, phone, progress)
    elif arguments.step == "steady":
        results = test_steady(models, phone, progress)
    else:
        with open("people.json", encoding="utf-8") as handle:
            people = json.load(handle)
        if arguments.step == "check":
            people = dict(list(people.items())[:1])
        results = test_accuracy(models, phone, progress, people)
        if arguments.step == "check":
            same = all(r["largest_score_difference"] < 0.01 for r in results)
            print("The phone and the computer agree." if same else "STOP: the phone gives other scores than the computer.")
    path = f"result_{arguments.step}_{safe_name(phone['model'])}.json"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(dict(phone=phone, date=time.strftime("%Y-%m-%d"), result=results), handle, indent=1)
    print("saved", path)


if __name__ == "__main__":
    main()
