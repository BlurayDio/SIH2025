import fs from "fs";
import crypto from "crypto";
import { getOrCreateKeysForUser } from "./keys_creator.mjs";

/**
 * AES-256-GCM decrypt
 */
function decryptData(encrypted, keyHex) {
  const key = Buffer.from(keyHex, "hex");
  const iv = Buffer.from(encrypted.iv, "hex");
  const tag = Buffer.from(encrypted.tag, "hex");
  const encryptedContent = Buffer.from(encrypted.content, "hex");

  const decipher = crypto.createDecipheriv("aes-256-gcm", key, iv);
  decipher.setAuthTag(tag);

  const decrypted = Buffer.concat([
    decipher.update(encryptedContent),
    decipher.final()
  ]);

  return decrypted.toString("utf8");
}

/**
 * Deanonymize by AadhaarHash
 */
export function deanonymizeData(aadhaarHash) {
  if (!aadhaarHash) {
    throw new Error("❌ AadhaarHash is required to fetch user keys");
  }

  // Step 1: Retrieve keys for Aadhaar
  const keys = getOrCreateKeysForUser(aadhaarHash);
  if (!keys || !keys.pdfKey || !keys.imageKey) {
    throw new Error("❌ No keys found for this AadhaarHash");
  }

  // Step 2: Load encrypted file
  const userFile = `./pseudonymized_user_${aadhaarHash}.json`;
  if (!fs.existsSync(userFile)) {
    throw new Error(`❌ No pseudonymized file found for Aadhaar hash ${aadhaarHash}`);
  }

  const allData = JSON.parse(fs.readFileSync(userFile, "utf8"));

  // Step 3: Decrypt all entries
  return allData.map(entry => ({
    aadhaarHash: entry.aadhaarHash,
    timestamp: entry.timestamp,
    pdfHash: entry.pdfHash,
    imgHash: entry.imgHash,
    decryptedPDF: decryptData(entry.encryptedPDF, keys.pdfKey),
    decryptedImage: decryptData(entry.encryptedImage, keys.imageKey)
  }));
}

/**
 * CLI usage:
 *   node deanonymizer.mjs <aadhaarHash>
 */
if (import.meta.url === `file://${process.argv[1]}`) {
  const aadhaarHash = process.argv[2];

  if (!aadhaarHash) {
    console.error("❌ Usage: node deanonymizer.mjs <aadhaarHash>");
    process.exit(1);
  }

  try {
    const results = deanonymizeData(aadhaarHash);
    console.log("✅ De-anonymized results for Aadhaar:", aadhaarHash);
    console.log(JSON.stringify(results, null, 2));
  } catch (err) {
    console.error(err.message);
    process.exit(1);
  }
}
