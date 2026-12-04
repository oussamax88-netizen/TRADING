// Dragon Board - draw on your Windows desktop background.
// Compiled at runtime by DragonBoard.ps1 (Windows PowerShell 5.1, C# 5 syntax only).
using System;
using System.Collections.Generic;
using System.Drawing;
using System.Drawing.Drawing2D;
using System.Drawing.Imaging;
using System.IO;
using System.Runtime.InteropServices;
using System.Windows.Forms;
using Microsoft.Win32;

public static class DragonBoard
{
    [DllImport("user32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    static extern bool SystemParametersInfo(int uiAction, int uiParam, string pvParam, int fWinIni);

    [DllImport("user32.dll")]
    static extern bool SetProcessDPIAware();

    const int SPI_SETDESKWALLPAPER = 20;
    const int SPIF_UPDATEINIFILE = 1;
    const int SPIF_SENDCHANGE = 2;

    public static string Dir;

    public static string BasePath { get { return Path.Combine(Dir, "base.png"); } }
    public static string DrawingPath { get { return Path.Combine(Dir, "drawing.png"); } }

    public static void Init(string dir)
    {
        Dir = dir;
        Directory.CreateDirectory(dir);
        try { SetProcessDPIAware(); } catch { }
    }

    public static Size ScreenSize()
    {
        return Screen.PrimaryScreen.Bounds.Size;
    }

    // Loads an image without keeping the file locked.
    static Bitmap LoadBitmap(string path)
    {
        byte[] bytes = File.ReadAllBytes(path);
        using (MemoryStream ms = new MemoryStream(bytes))
        using (Image img = Image.FromStream(ms))
        {
            return new Bitmap(img);
        }
    }

    public static Bitmap LoadOrCreateBase(Size size)
    {
        if (File.Exists(BasePath))
        {
            try
            {
                Bitmap b = LoadBitmap(BasePath);
                if (b.Width == size.Width && b.Height == size.Height) return b;
                b.Dispose();
            }
            catch { }
        }
        Bitmap created = CreateJewelBackground(size.Width, size.Height);
        created.Save(BasePath, ImageFormat.Png);
        return created;
    }

    public static Bitmap LoadDrawing(Size size)
    {
        Bitmap layer = new Bitmap(size.Width, size.Height, PixelFormat.Format32bppArgb);
        if (File.Exists(DrawingPath))
        {
            try
            {
                using (Bitmap old = LoadBitmap(DrawingPath))
                using (Graphics g = Graphics.FromImage(layer))
                {
                    g.InterpolationMode = InterpolationMode.HighQualityBicubic;
                    g.DrawImage(old, 0, 0, size.Width, size.Height);
                }
            }
            catch { }
        }
        return layer;
    }

    public static void SaveDrawing(Bitmap drawing)
    {
        drawing.Save(DrawingPath, ImageFormat.Png);
    }

    public static void ApplyWallpaper(Bitmap baseImg, Bitmap drawing)
    {
        using (Bitmap final = new Bitmap(baseImg.Width, baseImg.Height, PixelFormat.Format32bppArgb))
        {
            using (Graphics g = Graphics.FromImage(final))
            {
                g.DrawImage(baseImg, 0, 0, baseImg.Width, baseImg.Height);
                g.DrawImage(drawing, 0, 0, baseImg.Width, baseImg.Height);
            }

            // Alternate file names so Windows never shows a cached old wallpaper.
            string a = Path.Combine(Dir, "wallpaper_a.png");
            string b = Path.Combine(Dir, "wallpaper_b.png");
            string target = File.Exists(a) ? b : a;
            string other = target == a ? b : a;
            final.Save(target, ImageFormat.Png);

            using (RegistryKey key = Registry.CurrentUser.OpenSubKey(@"Control Panel\Desktop", true))
            {
                if (key != null)
                {
                    key.SetValue("WallpaperStyle", "10"); // Fill
                    key.SetValue("TileWallpaper", "0");
                }
            }
            SystemParametersInfo(SPI_SETDESKWALLPAPER, 0, target, SPIF_UPDATEINIFILE | SPIF_SENDCHANGE);
            try { if (File.Exists(other)) File.Delete(other); } catch { }
        }
    }

    // Puts the current board (background + saved drawing) on the desktop without opening the board.
    public static void ApplyOnly()
    {
        Size s = ScreenSize();
        using (Bitmap b = LoadOrCreateBase(s))
        using (Bitmap d = LoadDrawing(s))
        {
            ApplyWallpaper(b, d);
        }
    }

    public static void RunBoard()
    {
        Application.EnableVisualStyles();
        Application.Run(new BoardForm());
    }

    // ---------- Background art: a glowing "dragon jewel" orb ----------

    static PointF[] StarPoints(float cx, float cy, float outer, float inner)
    {
        PointF[] pts = new PointF[10];
        for (int i = 0; i < 10; i++)
        {
            double ang = -Math.PI / 2 + i * Math.PI / 5;
            float r = (i % 2 == 0) ? outer : inner;
            pts[i] = new PointF(cx + (float)(Math.Cos(ang) * r), cy + (float)(Math.Sin(ang) * r));
        }
        return pts;
    }

    static void DrawOrb(Graphics g, float cx, float cy, float r, int stars)
    {
        // Outer glow
        for (int i = 14; i >= 1; i--)
        {
            float gr = r + i * r * 0.07f;
            int alpha = (int)(10 + (14 - i) * 2.2);
            using (SolidBrush glow = new SolidBrush(Color.FromArgb(alpha, 255, 140, 20)))
                g.FillEllipse(glow, cx - gr, cy - gr, gr * 2, gr * 2);
        }

        // Orb body
        using (GraphicsPath path = new GraphicsPath())
        {
            path.AddEllipse(cx - r, cy - r, r * 2, r * 2);
            using (PathGradientBrush pgb = new PathGradientBrush(path))
            {
                pgb.CenterPoint = new PointF(cx - r * 0.25f, cy - r * 0.3f);
                pgb.CenterColor = Color.FromArgb(255, 255, 236, 140);
                pgb.SurroundColors = new Color[] { Color.FromArgb(255, 214, 82, 0) };
                g.FillPath(pgb, path);
            }
        }
        using (Pen rim = new Pen(Color.FromArgb(160, 140, 40, 0), Math.Max(2f, r * 0.02f)))
            g.DrawEllipse(rim, cx - r, cy - r, r * 2, r * 2);

        // Stars inside
        float sr = r * 0.17f;
        PointF[] centers;
        if (stars <= 1) centers = new PointF[] { new PointF(cx, cy) };
        else if (stars == 2) centers = new PointF[] { new PointF(cx - r * 0.25f, cy), new PointF(cx + r * 0.25f, cy) };
        else if (stars == 3) centers = new PointF[] { new PointF(cx, cy - r * 0.28f), new PointF(cx - r * 0.27f, cy + r * 0.2f), new PointF(cx + r * 0.27f, cy + r * 0.2f) };
        else centers = new PointF[] { new PointF(cx - r * 0.26f, cy - r * 0.26f), new PointF(cx + r * 0.26f, cy - r * 0.26f), new PointF(cx - r * 0.26f, cy + r * 0.26f), new PointF(cx + r * 0.26f, cy + r * 0.26f) };
        using (SolidBrush starBrush = new SolidBrush(Color.FromArgb(255, 200, 20, 20)))
        using (Pen starEdge = new Pen(Color.FromArgb(200, 120, 0, 0), Math.Max(1f, r * 0.01f)))
        {
            foreach (PointF c in centers)
            {
                PointF[] pts = StarPoints(c.X, c.Y, sr, sr * 0.45f);
                g.FillPolygon(starBrush, pts);
                g.DrawPolygon(starEdge, pts);
            }
        }

        // Shine highlights
        using (SolidBrush shine = new SolidBrush(Color.FromArgb(150, 255, 255, 255)))
            g.FillEllipse(shine, cx - r * 0.62f, cy - r * 0.7f, r * 0.42f, r * 0.26f);
        using (SolidBrush shine2 = new SolidBrush(Color.FromArgb(90, 255, 255, 255)))
            g.FillEllipse(shine2, cx + r * 0.35f, cy + r * 0.45f, r * 0.18f, r * 0.12f);
    }

    public static Bitmap CreateJewelBackground(int w, int h)
    {
        Bitmap bmp = new Bitmap(w, h, PixelFormat.Format32bppArgb);
        using (Graphics g = Graphics.FromImage(bmp))
        {
            g.SmoothingMode = SmoothingMode.AntiAlias;

            // Deep night-sky gradient
            using (LinearGradientBrush bg = new LinearGradientBrush(new Rectangle(0, 0, w, h),
                Color.FromArgb(255, 10, 14, 40), Color.FromArgb(255, 2, 3, 10), LinearGradientMode.Vertical))
                g.FillRectangle(bg, 0, 0, w, h);

            // Soft nebula behind the big jewel
            float scale = Math.Min(w, h);
            using (GraphicsPath neb = new GraphicsPath())
            {
                neb.AddEllipse(w * 0.5f - scale * 0.7f, h * 0.5f - scale * 0.55f, scale * 1.4f, scale * 1.1f);
                using (PathGradientBrush nb = new PathGradientBrush(neb))
                {
                    nb.CenterColor = Color.FromArgb(90, 120, 40, 140);
                    nb.SurroundColors = new Color[] { Color.FromArgb(0, 0, 0, 0) };
                    g.FillPath(nb, neb);
                }
            }

            // Little twinkling stars
            Random rnd = new Random(7);
            int count = (w * h) / 6000;
            for (int i = 0; i < count; i++)
            {
                float x = (float)(rnd.NextDouble() * w);
                float y = (float)(rnd.NextDouble() * h);
                float s = (float)(rnd.NextDouble() * 2.2 + 0.6);
                int a = rnd.Next(60, 220);
                using (SolidBrush b = new SolidBrush(Color.FromArgb(a, 255, 250, 230)))
                    g.FillEllipse(b, x, y, s, s);
            }

            // One big jewel in the middle, small ones floating around it
            DrawOrb(g, w * 0.5f, h * 0.5f, scale * 0.17f, 4);
            DrawOrb(g, w * 0.18f, h * 0.25f, scale * 0.05f, 1);
            DrawOrb(g, w * 0.82f, h * 0.22f, scale * 0.06f, 2);
            DrawOrb(g, w * 0.12f, h * 0.75f, scale * 0.045f, 3);
            DrawOrb(g, w * 0.88f, h * 0.72f, scale * 0.055f, 4);
            DrawOrb(g, w * 0.32f, h * 0.88f, scale * 0.035f, 2);
            DrawOrb(g, w * 0.68f, h * 0.9f, scale * 0.04f, 1);
        }
        return bmp;
    }

    // Writes a 256x256 jewel icon (PNG inside an .ico container) for the desktop shortcut.
    public static void SaveIcon(string path)
    {
        using (Bitmap bmp = new Bitmap(256, 256, PixelFormat.Format32bppArgb))
        {
            using (Graphics g = Graphics.FromImage(bmp))
            {
                g.SmoothingMode = SmoothingMode.AntiAlias;
                g.Clear(Color.Transparent);
                DrawOrb(g, 128, 128, 100, 4);
            }
            byte[] png;
            using (MemoryStream ms = new MemoryStream())
            {
                bmp.Save(ms, ImageFormat.Png);
                png = ms.ToArray();
            }
            using (FileStream fs = new FileStream(path, FileMode.Create))
            using (BinaryWriter bw = new BinaryWriter(fs))
            {
                bw.Write((short)0); bw.Write((short)1); bw.Write((short)1);
                bw.Write((byte)0); bw.Write((byte)0); bw.Write((byte)0); bw.Write((byte)0);
                bw.Write((short)1); bw.Write((short)32);
                bw.Write(png.Length); bw.Write(22);
                bw.Write(png);
            }
        }
    }
}

// ---------- The drawing board window ----------
public class BoardForm : Form
{
    Bitmap baseImg;
    Bitmap drawing;
    List<Bitmap> undo = new List<Bitmap>();

    Color penColor = Color.White;
    float penSize = 6f;
    bool eraser = false;

    bool isDrawing = false;
    bool strokeErases = false;
    Point last;

    Panel toolbar;
    List<Button> colorButtons = new List<Button>();
    List<Button> sizeButtons = new List<Button>();
    Button eraserButton;
    Point dragStart;
    bool draggingBar = false;

    public BoardForm()
    {
        Text = "Dragon Board";
        FormBorderStyle = FormBorderStyle.None;
        StartPosition = FormStartPosition.Manual;
        Bounds = Screen.PrimaryScreen.Bounds;
        TopMost = true;
        KeyPreview = true;
        DoubleBuffered = true;
        Cursor = Cursors.Cross;
        BackColor = Color.Black;

        Size s = DragonBoard.ScreenSize();
        baseImg = DragonBoard.LoadOrCreateBase(s);
        drawing = DragonBoard.LoadDrawing(s);

        BuildToolbar();

        MouseDown += OnDown;
        MouseMove += OnMove;
        MouseUp += OnUp;
        KeyDown += OnKey;
    }

    Button MakeButton(string text, int width, EventHandler click)
    {
        Button b = new Button();
        b.Text = text;
        b.Width = width;
        b.Height = 36;
        b.FlatStyle = FlatStyle.Flat;
        b.FlatAppearance.BorderSize = 1;
        b.FlatAppearance.BorderColor = Color.FromArgb(90, 90, 110);
        b.BackColor = Color.FromArgb(45, 45, 60);
        b.ForeColor = Color.White;
        b.Font = new Font("Segoe UI", 9.5f, FontStyle.Bold);
        b.Margin = new Padding(3);
        b.Cursor = Cursors.Hand;
        b.TabStop = false;
        b.Click += click;
        return b;
    }

    void BuildToolbar()
    {
        toolbar = new Panel();
        toolbar.BackColor = Color.FromArgb(28, 28, 38);
        toolbar.Cursor = Cursors.SizeAll;

        FlowLayoutPanel flow = new FlowLayoutPanel();
        flow.AutoSize = true;
        flow.WrapContents = false;
        flow.Padding = new Padding(6);
        flow.BackColor = Color.Transparent;
        flow.Cursor = Cursors.SizeAll;

        Label title = new Label();
        title.Text = "DRAGON BOARD";
        title.ForeColor = Color.Orange;
        title.Font = new Font("Segoe UI", 10f, FontStyle.Bold);
        title.AutoSize = true;
        title.Margin = new Padding(6, 12, 10, 3);
        flow.Controls.Add(title);

        Color[] colors = new Color[] {
            Color.White, Color.Black, Color.FromArgb(230, 40, 40), Color.Orange, Color.Gold,
            Color.LimeGreen, Color.DeepSkyBlue, Color.MediumPurple, Color.HotPink
        };
        foreach (Color c in colors)
        {
            Color captured = c;
            Button b = MakeButton("", 32, delegate { SelectColor(captured); });
            b.BackColor = captured;
            b.Tag = captured;
            colorButtons.Add(b);
            flow.Controls.Add(b);
        }
        flow.Controls.Add(MakeButton("More...", 64, delegate { PickCustomColor(); }));

        float[] sizes = new float[] { 3f, 6f, 12f, 24f };
        string[] names = new string[] { "S", "M", "L", "XL" };
        for (int i = 0; i < sizes.Length; i++)
        {
            float captured = sizes[i];
            Button b = MakeButton(names[i], 40, delegate { SelectSize(captured); });
            b.Tag = captured;
            b.Margin = new Padding(i == 0 ? 14 : 3, 3, 3, 3);
            sizeButtons.Add(b);
            flow.Controls.Add(b);
        }

        eraserButton = MakeButton("Eraser", 70, delegate { eraser = !eraser; RefreshToolbar(); });
        eraserButton.Margin = new Padding(14, 3, 3, 3);
        flow.Controls.Add(eraserButton);
        flow.Controls.Add(MakeButton("Undo", 60, delegate { Undo(); }));
        flow.Controls.Add(MakeButton("Clear All", 84, delegate { ClearAll(); }));

        Button done = MakeButton("Done", 80, delegate { FinishAndClose(); });
        done.BackColor = Color.FromArgb(210, 110, 0);
        done.FlatAppearance.BorderColor = Color.Orange;
        done.Margin = new Padding(14, 3, 3, 3);
        flow.Controls.Add(done);

        toolbar.Controls.Add(flow);
        Controls.Add(toolbar);
        flow.PerformLayout();
        toolbar.Size = new Size(flow.PreferredSize.Width, flow.PreferredSize.Height);
        toolbar.Location = new Point((Width - toolbar.Width) / 2, 12);

        // Let the user drag the toolbar out of the way by its background.
        MouseEventHandler down = delegate(object o, MouseEventArgs e) { draggingBar = true; dragStart = e.Location; };
        MouseEventHandler move = delegate(object o, MouseEventArgs e)
        {
            if (!draggingBar) return;
            Control src = (Control)o;
            Point p = PointToClient(src.PointToScreen(e.Location));
            toolbar.Location = new Point(p.X - dragStart.X - (src == toolbar ? 0 : src.Left),
                                         p.Y - dragStart.Y - (src == toolbar ? 0 : src.Top));
        };
        MouseEventHandler up = delegate { draggingBar = false; };
        foreach (Control c in new Control[] { toolbar, flow, title })
        {
            c.MouseDown += down; c.MouseMove += move; c.MouseUp += up;
        }

        RefreshToolbar();
    }

    void RefreshToolbar()
    {
        foreach (Button b in colorButtons)
        {
            bool sel = !eraser && ((Color)b.Tag).ToArgb() == penColor.ToArgb();
            b.FlatAppearance.BorderSize = sel ? 4 : 1;
            b.FlatAppearance.BorderColor = sel ? Color.Orange : Color.FromArgb(90, 90, 110);
        }
        foreach (Button b in sizeButtons)
        {
            bool sel = (float)b.Tag == penSize;
            b.BackColor = sel ? Color.FromArgb(210, 110, 0) : Color.FromArgb(45, 45, 60);
        }
        eraserButton.BackColor = eraser ? Color.FromArgb(210, 110, 0) : Color.FromArgb(45, 45, 60);
    }

    void SelectColor(Color c) { penColor = c; eraser = false; RefreshToolbar(); }
    void SelectSize(float s) { penSize = s; RefreshToolbar(); }

    void PickCustomColor()
    {
        using (ColorDialog dlg = new ColorDialog())
        {
            dlg.Color = penColor;
            dlg.FullOpen = true;
            if (dlg.ShowDialog(this) == DialogResult.OK) SelectColor(dlg.Color);
        }
    }

    void PushUndo()
    {
        undo.Add((Bitmap)drawing.Clone());
        if (undo.Count > 25) { undo[0].Dispose(); undo.RemoveAt(0); }
    }

    void Undo()
    {
        if (undo.Count == 0) return;
        drawing.Dispose();
        drawing = undo[undo.Count - 1];
        undo.RemoveAt(undo.Count - 1);
        Invalidate();
    }

    void ClearAll()
    {
        PushUndo();
        using (Graphics g = Graphics.FromImage(drawing)) g.Clear(Color.Transparent);
        Invalidate();
    }

    void FinishAndClose()
    {
        Cursor = Cursors.WaitCursor;
        try
        {
            DragonBoard.SaveDrawing(drawing);
            DragonBoard.ApplyWallpaper(baseImg, drawing);
        }
        catch (Exception ex)
        {
            MessageBox.Show(this, "Could not save the drawing:\n" + ex.Message, "Dragon Board");
        }
        Close();
    }

    void StrokeTo(Point a, Point b)
    {
        float width = strokeErases ? Math.Max(penSize * 2.5f, 16f) : penSize;
        using (Graphics g = Graphics.FromImage(drawing))
        {
            if (strokeErases)
            {
                g.CompositingMode = CompositingMode.SourceCopy;
                g.SmoothingMode = SmoothingMode.None;
            }
            else
            {
                g.SmoothingMode = SmoothingMode.AntiAlias;
            }
            Color c = strokeErases ? Color.Transparent : penColor;
            if (a == b)
            {
                using (SolidBrush br = new SolidBrush(c))
                    g.FillEllipse(br, a.X - width / 2, a.Y - width / 2, width, width);
            }
            else
            {
                using (Pen p = new Pen(c, width))
                {
                    p.StartCap = LineCap.Round;
                    p.EndCap = LineCap.Round;
                    p.LineJoin = LineJoin.Round;
                    g.DrawLine(p, a, b);
                }
            }
        }
        int pad = (int)Math.Ceiling(width) + 4;
        Rectangle r = Rectangle.FromLTRB(Math.Min(a.X, b.X) - pad, Math.Min(a.Y, b.Y) - pad,
                                         Math.Max(a.X, b.X) + pad, Math.Max(a.Y, b.Y) + pad);
        Invalidate(r);
    }

    void OnDown(object sender, MouseEventArgs e)
    {
        if (e.Button != MouseButtons.Left && e.Button != MouseButtons.Right) return;
        PushUndo();
        isDrawing = true;
        strokeErases = eraser || e.Button == MouseButtons.Right; // right mouse button = quick eraser
        last = e.Location;
        StrokeTo(last, last);
    }

    void OnMove(object sender, MouseEventArgs e)
    {
        if (!isDrawing) return;
        StrokeTo(last, e.Location);
        last = e.Location;
    }

    void OnUp(object sender, MouseEventArgs e)
    {
        isDrawing = false;
    }

    void OnKey(object sender, KeyEventArgs e)
    {
        if (e.KeyCode == Keys.Escape) FinishAndClose();
        else if (e.Control && e.KeyCode == Keys.Z) Undo();
        else if (e.KeyCode == Keys.E) { eraser = !eraser; RefreshToolbar(); }
    }

    protected override void OnPaint(PaintEventArgs e)
    {
        e.Graphics.CompositingQuality = CompositingQuality.HighSpeed;
        e.Graphics.InterpolationMode = InterpolationMode.NearestNeighbor;
        e.Graphics.DrawImageUnscaled(baseImg, 0, 0);
        e.Graphics.DrawImageUnscaled(drawing, 0, 0);
    }

    protected override void OnPaintBackground(PaintEventArgs e) { }

    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            if (baseImg != null) baseImg.Dispose();
            if (drawing != null) drawing.Dispose();
            foreach (Bitmap b in undo) b.Dispose();
            undo.Clear();
        }
        base.Dispose(disposing);
    }
}
