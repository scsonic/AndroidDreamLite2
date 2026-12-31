package com.scsonic.dreamlite2;

import android.content.Context;
import android.graphics.Matrix;
import android.graphics.RectF;
import android.graphics.drawable.Drawable;
import android.util.AttributeSet;
import android.view.GestureDetector;
import android.view.MotionEvent;
import android.view.ScaleGestureDetector;

import androidx.annotation.Nullable;
import androidx.appcompat.widget.AppCompatImageView;

/**
 * Full-screen ImageView supporting pinch-to-zoom, pan, double-tap zoom toggle,
 * and single-tap callback for toggling the top-left Back overlay.
 */
public class ZoomableImageView extends AppCompatImageView {

    public interface OnSingleTapListener {
        void onSingleTap();
    }

    private static final float MIN_SCALE = 1.0f;
    private static final float MAX_SCALE = 6.0f;
    private static final float DOUBLE_TAP_SCALE = 2.5f;

    private final Matrix drawMatrix = new Matrix();
    private final float[] matrixValues = new float[9];
    private float baseScale = 1.0f;
    private float currentZoom = 1.0f;
    private boolean initialized = false;

    private ScaleGestureDetector scaleDetector;
    private GestureDetector gestureDetector;
    private OnSingleTapListener singleTapListener;

    public ZoomableImageView(Context context) {
        super(context);
        init(context);
    }

    public ZoomableImageView(Context context, @Nullable AttributeSet attrs) {
        super(context, attrs);
        init(context);
    }

    public ZoomableImageView(Context context, @Nullable AttributeSet attrs, int defStyleAttr) {
        super(context, attrs, defStyleAttr);
        init(context);
    }

    private void init(Context context) {
        setScaleType(ScaleType.MATRIX);
        scaleDetector = new ScaleGestureDetector(context, new ScaleGestureDetector.SimpleOnScaleGestureListener() {
            @Override
            public boolean onScale(ScaleGestureDetector detector) {
                float factor = detector.getScaleFactor();
                float targetZoom = Math.max(MIN_SCALE, Math.min(MAX_SCALE, currentZoom * factor));
                float applied = targetZoom / currentZoom;
                currentZoom = targetZoom;
                drawMatrix.postScale(applied, applied, detector.getFocusX(), detector.getFocusY());
                fixBounds();
                setImageMatrix(drawMatrix);
                return true;
            }
        });

        gestureDetector = new GestureDetector(context, new GestureDetector.SimpleOnGestureListener() {
            @Override
            public boolean onSingleTapConfirmed(MotionEvent e) {
                if (singleTapListener != null) {
                    singleTapListener.onSingleTap();
                }
                return true;
            }

            @Override
            public boolean onDoubleTap(MotionEvent e) {
                if (currentZoom > 1.05f) {
                    resetZoom();
                } else {
                    float applied = DOUBLE_TAP_SCALE / currentZoom;
                    currentZoom = DOUBLE_TAP_SCALE;
                    drawMatrix.postScale(applied, applied, e.getX(), e.getY());
                    fixBounds();
                    setImageMatrix(drawMatrix);
                }
                return true;
            }

            @Override
            public boolean onScroll(MotionEvent e1, MotionEvent e2, float distanceX, float distanceY) {
                if (currentZoom > 1.01f) {
                    drawMatrix.postTranslate(-distanceX, -distanceY);
                    fixBounds();
                    setImageMatrix(drawMatrix);
                    return true;
                }
                return false;
            }
        });
    }

    public void setOnSingleTapListener(OnSingleTapListener listener) {
        this.singleTapListener = listener;
    }

    @Override
    protected void onSizeChanged(int w, int h, int oldw, int oldh) {
        super.onSizeChanged(w, h, oldw, oldh);
        initialized = false;
        resetZoom();
    }

    @Override
    public void setImageDrawable(@Nullable Drawable drawable) {
        super.setImageDrawable(drawable);
        initialized = false;
        post(this::resetZoom);
    }

    public void resetZoom() {
        Drawable d = getDrawable();
        int vw = getWidth();
        int vh = getHeight();
        if (d == null || vw <= 0 || vh <= 0) return;

        int dw = d.getIntrinsicWidth();
        int dh = d.getIntrinsicHeight();
        if (dw <= 0 || dh <= 0) return;

        float sx = (float) vw / dw;
        float sy = (float) vh / dh;
        baseScale = Math.min(sx, sy);
        currentZoom = 1.0f;

        float dx = (vw - dw * baseScale) * 0.5f;
        float dy = (vh - dh * baseScale) * 0.5f;

        drawMatrix.reset();
        drawMatrix.postScale(baseScale, baseScale);
        drawMatrix.postTranslate(dx, dy);
        setImageMatrix(drawMatrix);
        initialized = true;
    }

    private void fixBounds() {
        Drawable d = getDrawable();
        if (d == null) return;
        RectF rect = new RectF(0, 0, d.getIntrinsicWidth(), d.getIntrinsicHeight());
        drawMatrix.mapRect(rect);

        float vw = getWidth();
        float vh = getHeight();
        float dx = 0f;
        float dy = 0f;

        if (rect.width() <= vw) {
            dx = (vw - rect.width()) * 0.5f - rect.left;
        } else {
            if (rect.left > 0) dx = -rect.left;
            else if (rect.right < vw) dx = vw - rect.right;
        }

        if (rect.height() <= vh) {
            dy = (vh - rect.height()) * 0.5f - rect.top;
        } else {
            if (rect.top > 0) dy = -rect.top;
            else if (rect.bottom < vh) dy = vh - rect.bottom;
        }

        drawMatrix.postTranslate(dx, dy);
    }

    @Override
    public boolean onTouchEvent(MotionEvent event) {
        if (!initialized) resetZoom();
        scaleDetector.onTouchEvent(event);
        gestureDetector.onTouchEvent(event);
        return true;
    }
}
