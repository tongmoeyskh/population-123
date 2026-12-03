import "dotenv/config";
import express from "express";
import fs from "fs";
import path from "path";
import { createServer as createViteServer } from "vite";
import { GoogleGenAI, Type } from "@google/genai";
import {
  ALL_MODEL_SCHOOL_INDICATORS,
  buildIndicatorsCatalogText,
  MODEL_SCHOOL_STANDARDS,
} from "./server/modelSchoolData.ts";

const PORT = Number(process.env.PORT) || 3000;
const MODEL_NAME = "gemini-4-hydrogen";

const VALID_EVIDENCE_TYPES = [
  "report",
  "photo",
  "online",
  "directive",
  "attendance",
  "mou",
  "minutes",
  "tracking",
  "plan",
  "other",
] as const;

function getAiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === "MY_GEMINI_API_KEY") {
    throw new Error(
      "GEMINI_API_KEY មិនទាន់ត្រូវបានកំណត់នៅលើ Server ទេ។ សូមពិនិត្យ Settings > Secrets។"
    );
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        "User-Agent": "aistudio-build",
      },
    },
  });
}

async function withRetry<T>(fn: () => Promise<T>, maxAttempts = 3): Promise<T> {
  let lastErr: unknown;
  for (let attempt = 1; attempt <= maxAttempts; attempt++) {
    try {
      return await fn();
    } catch (err) {
      lastErr = err;
      const msg = err instanceof Error ? err.message : String(err || "");
      const isTransient =
        msg.includes("503") ||
        msg.includes("UNAVAILABLE") ||
        msg.includes("429") ||
        msg.includes("RESOURCE_EXHAUSTED");
      if (!isTransient || attempt === maxAttempts) break;
      await new Promise((r) => setTimeout(r, 700 * Math.pow(2, attempt - 1)));
    }
  }
  throw lastErr;
}

function normalizeErrorResponse(err: unknown): { status: number; message: string } {
  const raw = err instanceof Error ? err.message : String(err || "Unknown error");
  if (raw.includes("GEMINI_API_KEY")) {
    return { status: 400, message: raw };
  }
  if (raw.includes("403") || raw.includes("PERMISSION_DENIED")) {
    return {
      status: 403,
      message: "ការអនុញ្ញាត API Key ត្រូវបានបដិសេធ (403) — សូមពិនិត្យ GEMINI_API_KEY ក្នុង Settings > Secrets។",
    };
  }
  if (raw.includes("503") || raw.includes("UNAVAILABLE")) {
    return {
      status: 503,
      message: "ប្រព័ន្ធ AI កំពុងមានសំណើច្រើនបណ្តោះអាសន្ន (503) — សូមព្យាយាមម្ដងទៀតបន្តិចក្រោយ។",
    };
  }
  if (raw.includes("429") || raw.includes("RESOURCE_EXHAUSTED")) {
    return {
      status: 429,
      message: "លើសកម្រិតសំណើបណ្តោះអាសន្ន (429) — សូមរង់ចាំបន្តិចរួចសាកល្បងម្ដងទៀត។",
    };
  }
  if (raw.includes("400") || raw.includes("API_KEY_INVALID")) {
    return {
      status: 400,
      message: "API Key មិនត្រឹមត្រូវ (400) — សូមពិនិត្យ GEMINI_API_KEY ក្នុង Settings > Secrets។",
    };
  }
  return { status: 500, message: raw };
}

function findMatchedIndicator(stdId?: string, indicatorCode?: string) {
  const code = String(indicatorCode || "").trim();
  const sId = String(stdId || "").trim();
  if (!code) return null;
  if (sId) {
    const exact = ALL_MODEL_SCHOOL_INDICATORS.find(
      (it) => it.stdId === sId && it.code === code
    );
    if (exact) return exact;
  }
  return ALL_MODEL_SCHOOL_INDICATORS.find((it) => it.code === code) || null;
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: "2mb" }));

  // Health / Standards catalog endpoint
  app.get("/api/model-school/standards", (_req, res) => {
    res.json({
      standards: MODEL_SCHOOL_STANDARDS,
      totalIndicators: ALL_MODEL_SCHOOL_INDICATORS.length,
    });
  });

  // Search templates across all 70 Model School indicators
  app.post("/api/ai/search-templates", async (req, res) => {
    try {
      const {
        query = "",
        category = "",
        stdId = "",
        stdTitle = "",
        indicatorCode = "",
        indicatorText = "",
        methodText = "",
        useWebSearch = false,
      } = req.body || {};

      const cleanQuery = String(query || "").trim();
      const cleanCategory = String(category || "").trim();
      const matched = findMatchedIndicator(stdId, indicatorCode);

      if (!cleanQuery && !matched && !indicatorText) {
        res.status(400).json({
          error: "សូមវាយពាក្យស្វែងរក ឬជ្រើសរើសសូចនាករជាមុនសិន។",
        });
        return;
      }

      const ai = getAiClient();

      const indicatorFocus = matched
        ? `សូចនាករដែលបានជ្រើសរើស៖
- ស្តង់ដា៖ ${matched.stdTitle} (${matched.subTitle})
- លេខកូដ៖ ${matched.code} (${matched.key})
- ខ្លឹមសារសូចនាករ៖ ${matched.indicator}
- មធ្យោបាយផ្ទៀងផ្ទាត់ (តម្រូវការភស្តុតាង)៖
${matched.method}`
        : indicatorText
          ? `សូចនាករដែលបានជ្រើសរើស៖
- ស្តង់ដា៖ ${stdTitle}
- លេខកូដ៖ ${indicatorCode}
- ខ្លឹមសារសូចនាករ៖ ${indicatorText}
- មធ្យោបាយផ្ទៀងផ្ទាត់៖ ${methodText}`
          : "មិនបានកំណត់សូចនាករជាក់លាក់ទេ — សូមស្វែងរក និងផ្គូផ្គងទូទាំងសូចនាករទាំង ៧០ ខាងក្រោម។";

      const catalogContext = matched
        ? `បញ្ជីសូចនាករក្នុងស្តង់ដារតែមួយសម្រាប់យោងបន្ថែម៖\n${buildIndicatorsCatalogText(matched.stdId)}`
        : `បញ្ជីសូចនាករស្តង់ដាសាលារៀនគំរូទាំង ៧០ (៥ ស្តង់ដារ)៖\n${buildIndicatorsCatalogText()}`;

      const prompt = `អ្នកគឺជាអ្នកជំនាញអប់រំ និងការវាយតម្លៃស្តង់ដាសាលាបឋមសិក្សាគំរូ នៃក្រសួងអប់រំ យុវជន និងកីឡា (MoEYS) ប្រទេសកម្ពុជា។

${indicatorFocus}

ពាក្យស្វែងរករបស់អ្នកប្រើ៖ "${cleanQuery || "ស្វែងរកទម្រង់ឯកសារភស្តុតាងសម្រាប់សូចនាករនេះ"}"
ប្រភេទឯកសារដែលចង់បាន៖ "${cleanCategory || "គ្រប់ប្រភេទឯកសារ"}"

${catalogContext}

ភារកិច្ច៖
1. វិភាគតម្រូវការជាក់លាក់នៃមធ្យោបាយផ្ទៀងផ្ទាត់ក្នុងសូចនាករទាំង ៧០។
2. ស្នើទម្រង់ឯកសារ និងភស្តុតាងផ្លូវការចំនួន ៤ ទៅ ៦ ទម្រង់ជាភាសាខ្មែរ ដែលឆ្លើយតបត្រង់ៗទៅនឹងសំណើ និងអាចយកទៅប្រើប្រាស់ផ្ទៀងផ្ទាត់ក្នុងការវាយតម្លៃសាលារៀនគំរូបានពិតប្រាកដ។
3. បញ្ជាក់លេខកូដសូចនាករដែលត្រូវគ្នា (matchedCodes ឧ. ["១.១"] ឬ ["s1:១.១"] — សូមប្រើលេខកូដសូចនាករពិតដូចក្នុងបញ្ជី ឧ. "១.១", "៣.៣", "៨.២") និងចំណុចសំខាន់ៗដែលត្រូវមានក្នុងឯកសារនីមួយៗ (requiredItems)។
4. evidenceTypeId ត្រូវជ្រើសមួយក្នុងចំណោម៖ ${VALID_EVIDENCE_TYPES.join(", ")}។`;

      const structuredPromise = withRetry(() =>
        ai.models.generateContent({
          model: MODEL_NAME,
          contents: prompt,
        config: {
          systemInstruction:
            "ឆ្លើយជាភាសាខ្មែរផ្លូវការ ច្បាស់លាស់ ត្រឹមត្រូវតាមនីតិវិធីវាយតម្លៃសាលាបឋមសិក្សាសាធារណៈ (៧០ សូចនាករ)។ ផ្ដល់ JSON តាម Schema ប៉ុណ្ណោះ។",
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              summary: {
                type: Type.STRING,
                description:
                  "សេចក្ដីសង្ខេបខ្លីជាភាសាខ្មែរ អំពីតម្រូវការភស្តុតាង និងសូចនាករដែលត្រូវគ្នា។",
              },
              templates: {
                type: Type.ARRAY,
                items: {
                  type: Type.OBJECT,
                  properties: {
                    title: {
                      type: Type.STRING,
                      description: "ចំណងជើងទម្រង់ឯកសារផ្លូវការជាភាសាខ្មែរ",
                    },
                    categoryLabel: {
                      type: Type.STRING,
                      description:
                        "ប្រភេទទម្រង់ ឧ. របាយការណ៍, កំណត់ហេតុប្រជុំ, បញ្ជីវត្តមាន, ផែនការ, កិច្ចព្រមព្រៀង MOU, សៀវភៅតាមដាន, លិខិតបទដ្ឋាន",
                    },
                    evidenceTypeId: {
                      type: Type.STRING,
                      description:
                        "One of: report, photo, online, directive, attendance, mou, minutes, tracking, plan, other",
                    },
                    matchedCodes: {
                      type: Type.ARRAY,
                      items: { type: Type.STRING },
                      description:
                        "លេខកូដសូចនាករពាក់ព័ន្ធ ឧ. ['១.១', '១.២'] ឬ key ['s1:១.១']",
                    },
                    purpose: {
                      type: Type.STRING,
                      description:
                        "ការពន្យល់ខ្លីថាហេតុអ្វីឯកសារនេះបំពេញតម្រូវការមធ្យោបាយផ្ទៀងផ្ទាត់របស់សូចនាករ",
                    },
                    requiredItems: {
                      type: Type.ARRAY,
                      items: { type: Type.STRING },
                      description: "ធាតុផ្សំសំខាន់ៗ ៣–៥ ចំណុចដែលត្រូវមានក្នុងឯកសារ",
                    },
                    suggestedFileName: {
                      type: Type.STRING,
                      description: "ឈ្មោះឯកសារណែនាំសម្រាប់រក្សាទុក (គ្មាន .doc)",
                    },
                  },
                  required: [
                    "title",
                    "categoryLabel",
                    "evidenceTypeId",
                    "matchedCodes",
                    "purpose",
                    "requiredItems",
                    "suggestedFileName",
                  ],
                },
              },
            },
            required: ["summary", "templates"],
          },
        },
        })
      );

      const webSearchPromise = useWebSearch
        ? withRetry(() =>
            ai.models.generateContent({
              model: MODEL_NAME,
              contents: `ស្វែងរកគោលការណ៍ណែនាំ លិខិតបទដ្ឋាន និងទម្រង់ឯកសារស្តង់ដាសាលាបឋមសិក្សាគំរូ ក្រសួងអប់រំ យុវជន និងកីឡា កម្ពុជា (MoEYS Cambodia Model School standards) ពាក់ព័ន្ធនឹង៖ ${
                matched
                  ? `${matched.code} ${matched.indicator}`
                  : cleanQuery || indicatorText
              }។ សូមសង្ខេបខ្លីជាភាសាខ្មែរ។`,
              config: {
                tools: [{ googleSearch: {} }],
              },
            })
          ).catch((webErr) => ({ __webError: webErr }))
        : Promise.resolve(null);

      const [structuredResp, webResp] = await Promise.all([
        structuredPromise,
        webSearchPromise,
      ]);

      const parsed = JSON.parse((structuredResp.text ?? "{}").trim() || "{}");
      const templates = Array.isArray(parsed.templates)
        ? parsed.templates.map((t: Record<string, unknown>) => ({
            title: String(t.title || ""),
            categoryLabel: String(t.categoryLabel || "ទម្រង់ឯកសារ"),
            evidenceTypeId: VALID_EVIDENCE_TYPES.includes(
              String(t.evidenceTypeId) as (typeof VALID_EVIDENCE_TYPES)[number]
            )
              ? String(t.evidenceTypeId)
              : "report",
            matchedCodes: Array.isArray(t.matchedCodes)
              ? t.matchedCodes.map(String)
              : [],
            purpose: String(t.purpose || ""),
            requiredItems: Array.isArray(t.requiredItems)
              ? t.requiredItems.map(String)
              : [],
            suggestedFileName: String(t.suggestedFileName || t.title || "document"),
          }))
        : [];

      let webSummary = "";
      let webLinks: Array<{ title: string; uri: string }> = [];
      let webNotice = "";

      if (webResp) {
        if ("__webError" in webResp) {
          webNotice =
            "មិនអាចទាញប្រភព Google Search បន្ថែមបានទេនៅពេលនេះ ប៉ុន្តែទម្រង់ណែនាំខាងលើត្រូវបានរៀបចំរួចរាល់។";
        } else {
          webSummary = String(webResp.text || "").trim();
          const chunks =
            webResp.candidates?.[0]?.groundingMetadata?.groundingChunks || [];
          const seen = new Set<string>();
          for (const ch of chunks) {
            const uri = ch?.web?.uri;
            const title = ch?.web?.title;
            if (uri && !seen.has(uri)) {
              seen.add(uri);
              webLinks.push({
                title: String(title || uri),
                uri: String(uri),
              });
            }
          }
        }
      }

      res.json({
        summary: String(parsed.summary || ""),
        templates,
        webSummary,
        webLinks,
        webNotice,
      });
    } catch (err) {
      const { status, message } = normalizeErrorResponse(err);
      res.status(status).json({ error: message });
    }
  });

  // Generate complete official MoEYS document tailored to indicator requirements
  app.post("/api/ai/generate-template", async (req, res) => {
    try {
      const {
        templateTitle = "",
        categoryLabel = "",
        evidenceTypeId = "report",
        stdTitle = "",
        indicatorCode = "",
        indicatorText = "",
        methodText = "",
        schoolInfo = {},
        schoolStats = {},
        customNotes = "",
      } = req.body || {};

      const cleanTitle = String(templateTitle || "").trim();
      const matched = findMatchedIndicator("", indicatorCode);

      if (!cleanTitle && !matched && !indicatorText) {
        res.status(400).json({
          error: "សូមបញ្ចូលចំណងជើងឯកសារ ឬជ្រើសរើសសូចនាករជាមុនសិន។",
        });
        return;
      }

      const ai = getAiClient();

      const info = schoolInfo && typeof schoolInfo === "object" ? schoolInfo : {};
      const stats = schoolStats && typeof schoolStats === "object" ? schoolStats : {};

      const resolvedStdTitle = stdTitle || matched?.stdTitle || "";
      const resolvedCode = indicatorCode || matched?.code || "";
      const resolvedIndicator = indicatorText || matched?.indicator || "";
      const resolvedMethod = methodText || matched?.method || "";

      const prompt = `អ្នកគឺជាអ្នកជំនាញរៀបចំឯកសាររដ្ឋបាលសាលាបឋមសិក្សា នៃក្រសួងអប់រំ យុវជន និងកីឡា (MoEYS) ប្រទេសកម្ពុជា សម្រាប់ការវាយតម្លៃស្តង់ដាសាលារៀនគំរូ (៧០ សូចនាករ)។

សូមផលិតឯកសារផ្លូវការពេញលេញ ត្រឹមត្រូវតាមទម្រង់រដ្ឋបាលខ្មែរ និងបំពេញគ្រប់តម្រូវការភស្តុតាង៖
- ចំណងជើងឯកសារដែលត្រូវផលិត៖ ${cleanTitle || `ឯកសារភស្តុតាង [${resolvedCode}] ${resolvedIndicator}`}
- ប្រភេទឯកសារ៖ ${categoryLabel || evidenceTypeId}
- ស្តង់ដា៖ ${resolvedStdTitle || "ស្តង់ដាសាលារៀនគំរូ"}
- កូដសូចនាករ៖ ${resolvedCode || "ទូទៅ"}
- ខ្លឹមសារសូចនាករ៖ ${resolvedIndicator || "—"}
- មធ្យោបាយផ្ទៀងផ្ទាត់ (ត្រូវបំពេញគ្រប់ចំណុចទាំងនេះក្នុងឯកសារ)៖
${resolvedMethod || "—"}
- កំណត់ចំណាំបន្ថែមពីអ្នកប្រើ៖ ${customNotes || "គ្មាន"}

ព័ត៌មានសាលារៀនពិតប្រាកដ (សូមបញ្ចូលទៅក្នុងខ្លឹមសារឯកសារ)៖
- សាលារៀន៖ ${info.school || "សាលាបឋមសិក្សា"} (កូដសាលា៖ ${info.schoolCode || "—"})
- ខេត្ត/រាជធានី៖ ${info.province || "—"} · ក្រុង/ស្រុក/ខណ្ឌ៖ ${info.district || "—"} · ឃុំ/សង្កាត់៖ ${info.commune || "—"}
- នាយកសាលា៖ ${info.director || "—"} · អ្នកត្រួតពិនិត្យ/រៀបចំ៖ ${info.evaluator || "—"}
- ឆ្នាំសិក្សា៖ ${info.year || "២០២៦-២០២៧"}
- ស្ថិតិសិស្សក្នុងប្រព័ន្ធបច្ចុប្បន្ន៖ ${JSON.stringify(stats)}

ការណែនាំលម្អិតសម្រាប់រចនាសម្ព័ន្ធឯកសារ៖
1. docTitle: ចំណងជើងផ្លូវការជាភាសាខ្មែរ (ឧ. របាយការណ៍..., កំណត់ហេតុប្រជុំ..., ផែនការសកម្មភាព..., កិច្ចព្រមព្រៀង...)
2. docSubtitle: ចំណងជើងរង ឬកម្មវត្ថុពាក់ព័ន្ធសូចនាករ
3. referenceNo: លេខលិខិតយោងតាមទម្រង់រដ្ឋបាលខ្មែរ ឧ. "លេខៈ ........../២៦ ស.គ"
4. intro: សេចក្ដីផ្ដើមផ្លូវការ យោងតាមស្ថានភាពសាលា និងគោលបំណងសូចនាករ
5. sections: រៀបចំ ៣ ទៅ ៥ ផ្នែក ដែលគ្របដណ្តប់គ្រប់ចំណុចក្នុង «មធ្យោបាយផ្ទៀងផ្ទាត់»។ បើឯកសារសមស្របមានតារាង (ឧ. តារាងស្ថិតិ, តារាងសកម្មភាព/ផែនការ, បញ្ជីវត្តមាន, តារាងតាមដាន, តារាងផ្ទៀងផ្ទាត់លទ្ធផល) សូមកំណត់ hasTable: true និងបញ្ចូល tableHeaders + tableRows ឲ្យស្មើចំនួនជួរឈរ និងមានទិន្នន័យគំរូ/ទិន្នន័យសាលាជាក់ស្ដែង។
6. conclusion: សេចក្ដីសន្និដ្ឋាន និងការប្ដេជ្ញាចិត្តអនុវត្ត
7. leftSignerRole: តួនាទីអ្នកឯកភាពខាងឆ្វេង ឧ. "បានឃើញ និងឯកភាព\\nនាយកសាលា"
8. rightSignerRole: តួនាទីអ្នករៀបចំខាងស្ដាំ ឧ. "អ្នករៀបចំឯកសារ" ឬ "លេខាធិការ"
9. evidenceChecklist: បញ្ជីត្រួតពិនិត្យ ៣–៥ ចំណុច មុនពេលនាយកសាលាដាក់ឯកសារនេះជាភស្តុតាងវាយតម្លៃ។`;

      const response = await withRetry(() =>
        ai.models.generateContent({
          model: MODEL_NAME,
          contents: prompt,
        config: {
          systemInstruction:
            "អ្នកជាមន្ត្រីរដ្ឋបាលអប់រំជំនាញភាសាខ្មែរ។ ផលិតឯកសារផ្លូវការក្រសួងអប់រំ យុវជន និងកីឡា ដោយប្រើភាសាខ្មែរស្តង់ដា រាជការ ច្បាស់លាស់ និងត្រឹមត្រូវតាមលក្ខខណ្ឌតម្រូវនៃសូចនាករ។ ផ្ដល់ JSON តាម Schema ប៉ុណ្ណោះ។",
          responseMimeType: "application/json",
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              docTitle: { type: Type.STRING },
              docSubtitle: { type: Type.STRING },
              referenceNo: { type: Type.STRING },
              intro: { type: Type.STRING },
              sections: {
                type: Type.ARRAY,
                items: {
                  type: Type.OBJECT,
                  properties: {
                    heading: { type: Type.STRING },
                    paragraphs: {
                      type: Type.ARRAY,
                      items: { type: Type.STRING },
                    },
                    bullets: {
                      type: Type.ARRAY,
                      items: { type: Type.STRING },
                    },
                    hasTable: { type: Type.BOOLEAN },
                    tableCaption: { type: Type.STRING },
                    tableHeaders: {
                      type: Type.ARRAY,
                      items: { type: Type.STRING },
                    },
                    tableRows: {
                      type: Type.ARRAY,
                      items: {
                        type: Type.ARRAY,
                        items: { type: Type.STRING },
                      },
                    },
                  },
                  required: [
                    "heading",
                    "paragraphs",
                    "bullets",
                    "hasTable",
                    "tableCaption",
                    "tableHeaders",
                    "tableRows",
                  ],
                },
              },
              conclusion: { type: Type.STRING },
              leftSignerRole: { type: Type.STRING },
              rightSignerRole: { type: Type.STRING },
              evidenceChecklist: {
                type: Type.ARRAY,
                items: { type: Type.STRING },
              },
            },
            required: [
              "docTitle",
              "docSubtitle",
              "referenceNo",
              "intro",
              "sections",
              "conclusion",
              "leftSignerRole",
              "rightSignerRole",
              "evidenceChecklist",
            ],
          },
        },
        })
      );

      const doc = JSON.parse((response.text ?? "{}").trim() || "{}");
      res.json({ doc });
    } catch (err) {
      const { status, message } = normalizeErrorResponse(err);
      res.status(status).json({ error: message });
    }
  });

  if (process.env.NODE_ENV !== "production") {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), "dist");
    app.use(express.static(distDir));
    app.get("*", (_req, res) => {
      res.sendFile(path.join(distDir, "index.html"));
    });
  }

  app.listen(PORT, "0.0.0.0", () => {
    console.log(`Server listening on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error("Failed to start server:", err);
  process.exit(1);
});
