import fs from "fs";
import crypto from "crypto";
import pdfParse from "pdf-parse";

// ------------------ Encryption helpers ------------------
function encryptData(data, keyHex) {
  const key = Buffer.from(keyHex, "hex");
  const iv = crypto.randomBytes(12);
  const cipher = crypto.createCipheriv("aes-256-gcm", key, iv);

  const encrypted = Buffer.concat([cipher.update(data, "utf8"), cipher.final()]);
  const tag = cipher.getAuthTag();

  return {
    iv: iv.toString("hex"),
    tag: tag.toString("hex"),
    content: encrypted.toString("hex"),
  };
}

function hashContent(content) {
  return crypto.createHash("sha256").update(content).digest("hex");
}

function generateRandomKey() {
  return crypto.randomBytes(32).toString("hex");
}

// ------------------ Pseudonymization ------------------
async function pseudonymizeFiles() {
  // 🔒 Hardcoded paths
  const pdf = "./study.pdf";
  const img = "./pose.jpg";

  // Read PDF and extract text
  const pdfBuffer = fs.readFileSync(pdf);
  const pdfData = await pdfParse(pdfBuffer);

  // Read Image as base64 string
  const imgBuffer = fs.readFileSync(img);
  const imgBase64 = imgBuffer.toString("base64");

  // Encrypt them with random keys
  const encPDF = encryptData(pdfData.text, generateRandomKey());
  const encIMG = encryptData(imgBase64, generateRandomKey());

  // Save results
  const outputFile = "./pseudonymized_output.json";
  const record = {
    timestamp: new Date().toISOString(),
    pdfHash: hashContent(pdfData.text),
    imgHash: hashContent(imgBase64),
    encryptedPDF: encPDF,
    encryptedImage: encIMG,
  };

  fs.writeFileSync(outputFile, JSON.stringify(record, null, 2), { mode: 0o600 });
  console.log(`✅ Data pseudonymized and stored in ${outputFile}`);
}

pseudonymizeFiles().catch(console.error);
