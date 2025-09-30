import fs from "fs";
import crypto from "crypto";
import { getOrCreateKeysForUser } from "./keys_creator.mjs";

/**
 * AES-256-GCM encrypt
 */
function encryptData(data, keyHex) {
  const key = Buffer.from(keyHex, "hex");
  const iv = crypto.randomBytes(12);
  const cipher = crypto.createCipheriv("aes-256-gcm", key, iv);

  const encrypted = Buffer.concat([cipher.update(data, "utf8"), cipher.final()]);
  const tag = cipher.getAuthTag();

  return {
    iv: iv.toString("hex"),
    tag: tag.toString("hex"),
    content: encrypted.toString("hex")
  };
}

/**
 * Hash content to check duplicates
 */
function hashContent(content) {
  return crypto.createHash("sha256").update(content).digest("hex");
}

/**
 * Pseudonymize PDF text content
 */
export function pseudonymizePDF(pdfText, aadhaarHash) {
  const keys = getOrCreateKeysForUser(aadhaarHash);
  return encryptData(pdfText, keys.pdfKey);
}

/**
 * Pseudonymize Image Alphanumeric Code
 */
export function pseudonymizeImageCode(imageCode, aadhaarHash) {
  const keys = getOrCreateKeysForUser(aadhaarHash);
  return encryptData(imageCode, keys.imageKey);
}

/**
 * Save encrypted data into a user-specific JSON file,
 * skipping duplicates
 */
function saveEncryptedData(aadhaarHash, rawPDF, rawIMG, encPDF, encIMG) {
  const userFile = `./pseudonymized_user_${aadhaarHash}.json`;
  let allData = [];

  if (fs.existsSync(userFile)) {
    try {
      allData = JSON.parse(fs.readFileSync(userFile, "utf8"));
    } catch {
      allData = [];
    }
  }

  const pdfHash = hashContent(rawPDF);
  const imgHash = hashContent(rawIMG);

  // Check if same hashes already exist
  const exists = allData.some(entry => 
    entry.pdfHash === pdfHash && entry.imgHash === imgHash
  );

  if (exists) {
    console.log("⚠️ This PDF/Image pair has already been pseudonymized for this user.");
    return;
  }

  allData.push({
    aadhaarHash,
    timestamp: new Date().toISOString(),
    pdfHash,
    imgHash,
    encryptedPDF: encPDF,
    encryptedImage: encIMG
  });

  fs.writeFileSync(userFile, JSON.stringify(allData, null, 2), { mode: 0o600 });
  console.log(`✅ Data pseudonymized and stored in ${userFile}`);
}

/**
 * CLI Demo
 * Usage:
 *   node pseudoanonymizer.mjs <aadhaarHash> "PDF_CONTENT" "IMGCODE123"
 */
if (import.meta.url === `file://${process.argv[1]}`) {
  const [aadhaarHash, pdfSample, imgCode] = process.argv.slice(2);

  if (!aadhaarHash || !pdfSample || !imgCode) {
    console.error("❌ Usage: node pseudoanonymizer.mjs <aadhaarHash> <pdfText> <imageCode>");
    process.exit(1);
  }

  const encPDF = pseudonymizePDF(pdfSample, aadhaarHash);
  const encIMG = pseudonymizeImageCode(imgCode, aadhaarHash);

  saveEncryptedData(aadhaarHash, pdfSample, imgCode, encPDF, encIMG);
}
