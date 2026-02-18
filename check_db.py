from database_manager import DatabaseManager
import pandas as pd

def check_db():
    db = DatabaseManager()
    conn = db._get_connection()
    
    # Count tickers
    cursor = conn.cursor()
    cursor.execute("SELECT COUNT(DISTINCT ticker) FROM prices")
    count = cursor.fetchone()[0]
    print(f"Total Tickers in DB: {count}")
    
    # Get list of tickers and their date ranges
    print("\nSample Tickers & Ranges:")
    cursor.execute("SELECT ticker, MIN(date), MAX(date), COUNT(*) FROM prices GROUP BY ticker ORDER BY COUNT(*) DESC LIMIT 20")
    for row in cursor.fetchall():
        print(f"  {row[0]}: {row[1]} to {row[2]} ({row[3]} records)")
        
    # Check specifically for QQQ and SPY
    print("\nCore ETFs:")
    for t in ['SPY', 'QQQ']:
        cursor.execute("SELECT MIN(date), MAX(date), COUNT(*) FROM prices WHERE ticker = ?", (t,))
        row = cursor.fetchone()
        print(f"  {t}: {row[0]} to {row[1]} ({row[2]} records)")
        
    conn.close()

if __name__ == "__main__":
    check_db()
