import express from "express";
import multer from "multer";
import cors from "cors";
import fs from "fs";
import { pseudonymizePDF, pseudonymizeImageCode, saveEncryptedData } from "./pseudoanonymizer.mjs";

const app = express();
const upload = multer({ dest: "uploads/" });
const PORT = 3001;

app.use(cors());
app.use(express.json());

app.post(
  "/upload",
  upload.fields([
    { name: "pdfFile", maxCount: 1 },
    { name: "imgCodeFile", maxCount: 1 },
  ]),
  (req, res) => {
    try {
      const aadhaarHash = req.body.aadhaarHash;
      if (!aadhaarHash) {
        return res.status(400).json({ error: "Missing aadhaarHash field" });
      }

      const pdfFile = req.files["pdfFile"]?.[0];
      const imgCodeFile = req.files["imgCodeFile"]?.;
      if (!pdfFile || !imgCodeFile) {
        return res
          .status(400)
          .json({ error: "Both pdfFile and imgCodeFile are required" });
      }

      const pdfText = fs.readFileSync(pdfFile.path, "utf8");
      const imgCode = fs.readFileSync(imgCodeFile.path, "utf8");

      const encryptedPDF = pseudonymizePDF(pdfText, aadhaarHash);
      const encryptedImage = pseudonymizeImageCode(imgCode, aadhaarHash);

      saveEncryptedData(aadhaarHash, pdfText, imgCode, encryptedPDF, encryptedImage);

      // Cleanup uploads
      fs.unlinkSync(pdfFile.path);
      fs.unlinkSync(imgCodeFile.path);

      res.json({ encryptedPDF, encryptedImage });
    } catch (err) {
      console.error(err);
      res.status(500).json({ error: "Internal server error" });
    }
  }
);

app.listen(PORT, () => {
  console.log(`Server listening at http://localhost:${PORT}`);
});
