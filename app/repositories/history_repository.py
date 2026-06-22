import sqlite3
import os
import json
from datetime import datetime
from typing import List, Dict, Any, Optional

class HistoryRepository:
    def __init__(self, db_path: str = "history.db"):
        self.db_path = db_path
        self._init_db()

    def _get_connection(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        """
        Creates the database and history table if they do not exist.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    img1_b64 TEXT NOT NULL,
                    img2_b64 TEXT NOT NULL,
                    face1_b64 TEXT NOT NULL,
                    face2_b64 TEXT NOT NULL,
                    similarity REAL NOT NULL,
                    threshold REAL NOT NULL,
                    threshold_mode TEXT NOT NULL,
                    method TEXT NOT NULL,
                    components INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    category TEXT NOT NULL,
                    
                    face1_predicted_name TEXT,
                    face1_gender TEXT,
                    face1_expression TEXT,
                    face1_confidence REAL,
                    
                    face2_predicted_name TEXT,
                    face2_gender TEXT,
                    face2_expression TEXT,
                    face2_confidence REAL
                )
            """)
            conn.commit()

    def add_history(self, record: Dict[str, Any]) -> int:
        """
        Inserts a new comparison log record into the database.
        """
        sql = """
            INSERT INTO history (
                timestamp, img1_b64, img2_b64, face1_b64, face2_b64,
                similarity, threshold, threshold_mode, method, components,
                status, category,
                face1_predicted_name, face1_gender, face1_expression, face1_confidence,
                face2_predicted_name, face2_gender, face2_expression, face2_confidence
            ) VALUES (
                ?, ?, ?, ?, ?,
                ?, ?, ?, ?, ?,
                ?, ?,
                ?, ?, ?, ?, 
                ?, ?, ?, ?
            )
        """
        
        timestamp = record.get("timestamp", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        
        params = (
            timestamp,
            record["img1_b64"],
            record["img2_b64"],
            record["face1_b64"],
            record["face2_b64"],
            record["similarity"],
            record["threshold"],
            record["threshold_mode"],
            record["method"],
            record["components"],
            record["status"],
            record["category"],
            
            record.get("face1_predicted_name"),
            record.get("face1_gender"),
            record.get("face1_expression"),
            record.get("face1_confidence"),
            
            record.get("face2_predicted_name"),
            record.get("face2_gender"),
            record.get("face2_expression"),
            record.get("face2_confidence")
        )
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql, params)
            conn.commit()
            return cursor.lastrowid

    def get_all_history(self, limit: int = 50) -> List[Dict[str, Any]]:
        """
        Retrieves recent comparison logs ordered by timestamp descending.
        """
        sql = "SELECT * FROM history ORDER BY id DESC LIMIT ?"
        results = []
        
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (limit,))
            rows = cursor.fetchall()
            
            for row in rows:
                results.append(dict(row))
                
        return results

    def get_history_by_id(self, record_id: int) -> Optional[Dict[str, Any]]:
        """
        Retrieves a single comparison record by database primary key.
        """
        sql = "SELECT * FROM history WHERE id = ?"
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(sql, (record_id,))
            row = cursor.fetchone()
            if row:
                return dict(row)
        return None

    def clear_all(self):
        """
        Deletes all entries in the history table.
        """
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM history")
            conn.commit()
