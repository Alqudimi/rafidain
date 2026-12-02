<div dir="rtl">

# Rafidain — Iraqi Dialect Speech Transformer

[![CI](https://github.com/Alqudimi/rafidain/actions/workflows/ci.yml/badge.svg)](https://github.com/Alqudimi/rafidain/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/Alqudimi/rafidain/blob/main/LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/Alqudimi/rafidain?style=social)](https://github.com/Alqudimi/rafidain/stargazers)
[![GitHub issues](https://img.shields.io/github/issues/Alqudimi/rafidain)](https://github.com/Alqudimi/rafidain/issues)

**باك-إند إنتاجي لتحويل الصوت اللحظي للهجة العراقية بمعمارية نظيفة**

Production backend for real-time Iraqi-dialect speech conversion (Clean Architecture)

> بناء وصيانة [Abdulaziz Mohammed Alqudimi](https://github.com/Alqudimi) — Alqudimi Technology · abodx1234freey@gmail.com

---

## جدول المحتويات

- [نظرة عامة](#نظرة-عامة)
- [الميزات الرئيسية](#الميزات-الرئيسية)
- [كيف يعمل](#كيف-يعمل)
- [البدء السريع](#البدء-السريع)
  - [المتطلبات](#المتطلبات)
  - [التثبيت](#التثبيت)
  - [الاستخدام](#الاستخدام)
- [بنية المشروع](#بنية-المشروع)
- [التوثيق](#التوثيق)
- [المساهمة](#المساهمة)
- [الأمان](#الأمان)
- [الترخيص](#الترخيص)
- [الدعم](#الدعم)

## نظرة عامة

رافِدَين (Rafidain) — نظام تحويل الصوت اللحظي للهجة العراقية: باك-إند إنتاجي بمعمارية Clean Architecture ملتزمة بمبادئ SOLID، مع خط CI.

**Rafidain — Iraqi Dialect Speech Transformer** أحد مشاريع مجموعة [Alqudimi](https://github.com/Alqudimi?tab=repositories) — ذكاء اصطناعي، معالجة لغة عربية، أدوات مطورين، وهندسة قائمة على الأدلة. هذا المستودع يخدم مجال **ml-edu** وهو من نوع **research**.

**التقنيات المستخدمة:** Python · Clean Architecture · SOLID

## الميزات الرئيسية

- تحويل صوت لحظي للهجة العراقية
- معمارية نظيفة: نطاق وحالات استخدام ومحولات وبنية تحتية
- باك-إند إنتاجي ملتزم بـSOLID
- خط CI مدمج

## كيف يعمل

Dependency rule enforced: domain has zero framework imports; use cases orchestrate; adapters wrap speech models; infra provides runtime. Real-time constraints shaped the design.

## البدء السريع

### المتطلبات

- طرفية لينكس/ماك (bash)
- أدوات coreutils الأساسية

### التثبيت

```bash
pip install -r requirements.txt
```

### الاستخدام

```bash
python -m rafidain  # or per README
```

## بنية المشروع

| المسار | الغرض |
|---|---|
| `src/` | Clean-architecture layers |
| `.github/workflows/ci.yml` | CI |

## التوثيق

| المستند | اللغة | الغرض |
|---|---|---|
| [README_AR.md](README_AR.md) | العربية | هذا الملف — الدليل العربي الشامل |
| [README.md](README.md) | English | Project overview in English |
| [docs/GUIDE_AR.md](docs/GUIDE_AR.md) | العربية | الدليل الكامل خطوة بخطوة |
| [docs/GUIDE.md](docs/GUIDE.md) | English | Complete step-by-step guide |
| [docs/FAQ.md](docs/FAQ.md) | عربي + English | الأسئلة الشائعة |
| [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) | عربي + English | حل المشاكل الشائعة |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | English | تصميم النظام |
| [docs/SETUP.md](docs/SETUP.md) | English | التهيئة التفصيلية |
| [CONTRIBUTING.md](CONTRIBUTING.md) | English | دليل المساهمة |
| [SECURITY.md](SECURITY.md) | English | سياسة الأمان |

## المساهمة

المساهمات مرحب بها! اقرأ [CONTRIBUTING.md](CONTRIBUTING.md) لمعرفة سير العمل والمعايير. نُقدّر بشكل خاص مساهمات التوثيق بالعربية والإنجليزية معاً.

1. اعمل Fork للمستودع
2. أنشئ فرعاً (`git checkout -b feature/amazing`)
3. ارفع تغييراتك (`git commit -m "إضافة: ميزة رائعة"`)
4. ادفع الفرع (`git push origin feature/amazing`)
5. افتح Pull Request

## الأمان

وجدت مشكلة أمنية؟ اقرأ [SECURITY.md](SECURITY.md) — أبلغ عنها بشكل خاص فقط، وليس عبر المشاكل العامة.

## الترخيص

مرخص بموجب **رخصة MIT** — راجع [LICENSE](LICENSE) للنص الكامل.

```
MIT License — Copyright (c) 2026 Abdulaziz Mohammed Alqudimi
```

## الدعم

- 📖 راجع [التوثيق](#التوثيق) و[الأسئلة الشائعة](docs/FAQ.md) أولاً
- 🐛 [افتح مشكلة](../../issues/new/choose) للأخطاء أو طلبات الميزات
- 📧 راسل المشرف: abodx1234freey@gmail.com
- ⭐ امنح المستودع نجمة إذا ساعدك

---

**[⬆ العودة للأعلى](#readme)**

صُنع بـ ❤️ بواسطة [Abdulaziz Mohammed Alqudimi](https://github.com/Alqudimi) · [Alqudimi Technology](https://github.com/Alqudimi)

</div>
