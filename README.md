# Failure attribution and repair in LLM-based multi-agent systems

انتساب شکست و پایداری ارزیابی؛ بازیابی و ترمیم در سامانه‌های چندعاملی مبتنی بر مدل زبانی
پژوهش سمینار، امین نوری. استاد راهنما: دکتر باستان‌فرد.

| مسیر | کاربرد |
|---|---|
| `gap-a-attribution/Automated_FA/` | پرسش الف: اجرای تشخیص عامل و آزمایش‌های ورودی |
| `gap-b-repair/` | پرسش ب: پایلوت ترمیم (`pilot/`) و آزمایش سیم‌کشی با AG2 |
| `recount/` | بازشماری خروجی‌های ذخیره‌شده، بدون تماس با مدل |
| `figures/`، `data/` | نمودارهای پروپوزال و نتایج مشتق‌شده |

## دامنه

گزارش‌های خام، خروجی مدل‌ها، کش و رکورد تماس‌ها در این مخزن نیست. کلید API را در فایل `.env` بگذارید؛ این فایل commit نمی‌شود.

`Automated_FA` بر پایهٔ مخزن [Agents_Failure_Attribution](https://github.com/ag2ai/Agents_Failure_Attribution) است. فایل‌های `evaluate.py`، `test_evaluate.py`، `Lib/utils.py` و `Lib/local_model.py` بدون تغییر از آن آمده‌اند، `inference.py` تغییر کرده و بقیه برای این پژوهش نوشته شده است. مجوز MIT آن در `gap-a-attribution/LICENSE` است.

## پرسش الف

گزارش‌های Who&When را از مخزن اصلی در `gap-a-attribution/Who&When/` قرار دهید.

    cd gap-a-attribution
    pip install -r requirements-lite.txt
    cd Automated_FA
    python exp_identity/perturb.py "../Who&When/Hand-Crafted" exp_identity/data
    python exp_identity/run_identity.py --dry-run

بقیهٔ دستورها در توضیح ابتدای هر فایل آمده است. `run_ablation.py` و `data_tables.py` به فایل `hand_crafted_content_filter_scan.csv` هم نیاز دارند که فعلاً در مخزن نیست. بعضی آزمایش‌ها به بسته‌های دیگری مثل `scipy` و `google-genai` نیاز دارند.

## پرسش ب

    pip install -r gap-b-repair/requirements.txt
    cd gap-b-repair/pilot
    python test_handoff.py                 # بدون API
    python handoff.py --mock --tasks 3     # بدون API

## نمودارها و بازشماری

    pip install -r requirements.txt
    python figures/plot.py --font-dir PATH_TO_VAZIRMATN_TTF
    python recount/recount_inputs.py --workspace WORKSPACE --output inputs.json

اسکریپت‌های `recount/` ساختار پوشه‌های فضای کاری اصلی پژوهش (`cods/...`) را انتظار دارند.

## منابع داده و مجوز

- [Who&When](https://github.com/ag2ai/Agents_Failure_Attribution): MIT.
- [MP-Bench](https://github.com/yeonjun-in/multi-agent-eval-bench): Adobe Research License؛ مشتقات آن در `data/reference_sensitivity.json` فقط برای پژوهش غیرتجاری است.

متن مجوزها در `data/licenses/` آمده است. برای کدهای این مخزن هنوز مجوزی انتخاب نشده است.
